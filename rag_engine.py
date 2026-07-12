"""
rag_engine.py
--------------
Retrieval component of the Interview Trainer Agent.

This module loads the local interview knowledge base (role-specific
technical questions, behavioral scenarios, industry expectations, HR
guidelines, and a skills taxonomy) and retrieves the most relevant
chunks for a given user profile (job role, experience level,
resume/job-title text).

Two retrieval modes are supported:

  1. TF-IDF + cosine similarity (scikit-learn), fully offline, always
     available, requires no IBM credentials. This is the default and the
     fallback whenever IBM credentials aren't configured.
  2. Semantic retrieval using IBM watsonx.ai embeddings
     (`WatsonxEmbeddingClient` in watsonx_client.py) + cosine similarity
     over the embedded chunk vectors, when the user has entered watsonx
     credentials. This makes retrieval - not just generation - actually
     run against IBM's platform. Embeddings are computed once per
     knowledge-base version and cached to disk (data/embeddings_cache.json)
     since the local KB changes rarely and re-embedding on every app
     restart would be wasteful.

Both modes share the same role/skill-overlap boosting logic.

In a production deployment, this local knowledge base would be augmented
with live ingestion from recruitment portals, professional networks, and
company interview databases, then indexed into a hosted vector database
(e.g., Milvus on IBM Cloud). The retrieval interface below is written so
that swap-in is a drop-in replacement (see `Retriever.from_external_source`
stub at the bottom) - today it runs on a curated local JSON knowledge base,
which keeps the demo self-contained and free to run.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "knowledge_base.json")
EMBED_CACHE_PATH = os.path.join(os.path.dirname(__file__), "data", "embeddings_cache.json")


@dataclass
class Chunk:
    """A single retrievable unit of knowledge base content."""
    role: str
    section: str  # technical_questions | behavioral_questions | industry_expectations | hr_guidelines
    level: str = "Any"
    text: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillMatch:
    """Result of matching a resume/job-title against a role's skill taxonomy."""
    role: str
    matched_core: List[str] = field(default_factory=list)
    missing_core: List[str] = field(default_factory=list)
    matched_nice_to_have: List[str] = field(default_factory=list)
    match_percentage: float = 0.0


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _skill_in_text(skill: str, normalized_text: str) -> bool:
    """Whole-word / phrase aware substring match for a skill in resume text."""
    skill_lower = skill.lower()
    pattern = r"(?<![a-z0-9])" + re.escape(skill_lower) + r"(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


class Retriever:
    def __init__(self, data_path: str = DATA_PATH):
        with open(data_path, "r", encoding="utf-8") as f:
            self.kb = json.load(f)

        self.chunks: List[Chunk] = []
        self._build_chunks()

        corpus = [c.text for c in self.chunks]
        # ngram_range captures short multi-word phrases (e.g. "system design",
        # "unit testing") for sharper matching than unigrams alone.
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(corpus)

        # Semantic (IBM watsonx embeddings) index - built lazily, on demand,
        # by build_semantic_index() once the caller has valid credentials.
        self._kb_fingerprint = hashlib.sha256(
            json.dumps(corpus, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.semantic_matrix = None      # list[list[float]] once built
        self.semantic_model_id = None

    def _build_chunks(self):
        roles = self.kb.get("roles", {})
        for role_name, role_data in roles.items():
            alias_text = " ".join(role_data.get("aliases", []))
            skills_text = " ".join(role_data.get("core_skills", []) + role_data.get("nice_to_have_skills", []))

            for tq in role_data.get("technical_questions", []):
                text = (f"{role_name} {alias_text} {skills_text} {tq['level']} level technical "
                        f"interview question: {tq['question']} {tq['model_answer']} {tq.get('tips','')}")
                self.chunks.append(Chunk(
                    role=role_name, section="technical_questions",
                    level=tq["level"], text=text, payload=tq
                ))

            for bq in role_data.get("behavioral_questions", []):
                text = f"{role_name} {alias_text} behavioral interview question: {bq}"
                self.chunks.append(Chunk(
                    role=role_name, section="behavioral_questions",
                    text=text, payload={"question": bq}
                ))

            expectations = role_data.get("industry_expectations", "")
            if expectations:
                text = f"{role_name} {alias_text} industry expectations and interview format: {expectations}"
                self.chunks.append(Chunk(
                    role=role_name, section="industry_expectations",
                    text=text, payload={"industry_expectations": expectations}
                ))

        # Generic behavioral bank (role-agnostic)
        generic = self.kb.get("generic_behavioral_bank", {})
        for q in generic.get("questions", []):
            text = f"generic behavioral interview question applicable to all roles: {q} {generic.get('star_method_guide','')}"
            self.chunks.append(Chunk(
                role="Generic", section="behavioral_questions",
                text=text, payload={"question": q, "tips": generic.get("tips", "")}
            ))

        # HR guidelines (level-based + etiquette)
        hr = self.kb.get("hr_guidelines", {})
        for key, val in hr.items():
            text = f"HR guideline {key.replace('_',' ')}: {val}"
            self.chunks.append(Chunk(
                role="Generic", section="hr_guidelines",
                level=key, text=text, payload={key: val}
            ))

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _matched_resume_skills(self, role_filter: str, resume_text: str) -> set:
        normalized_resume = _normalize(resume_text) if resume_text else ""
        role_skills = []
        if role_filter and role_filter in self.kb.get("roles", {}):
            role_data = self.kb["roles"][role_filter]
            role_skills = role_data.get("core_skills", []) + role_data.get("nice_to_have_skills", [])

        matched = set()
        if normalized_resume and role_skills:
            for skill in role_skills:
                if _skill_in_text(skill, normalized_resume):
                    matched.add(skill.lower())
        return matched

    def _boosted_rank(self, sims, role_filter: str, resume_text: str, top_k: int) -> List[Chunk]:
        """Shared scoring/ranking logic used by both TF-IDF and semantic
        retrieval: role boost + resume skill-overlap boost on top of the
        raw similarity scores passed in."""
        matched_resume_skills = self._matched_resume_skills(role_filter, resume_text)

        scored = []
        for score, chunk in zip(sims, self.chunks):
            boosted = float(score)
            if role_filter:
                if chunk.role == role_filter:
                    boosted += 0.25
                elif chunk.role == "Generic":
                    boosted += 0.10

            if matched_resume_skills and chunk.section == "technical_questions":
                chunk_text_lower = chunk.text.lower()
                overlap = sum(1 for s in matched_resume_skills if s in chunk_text_lower)
                if overlap:
                    boosted += 0.08 * overlap  # reward chunks touching the candidate's actual skills

            scored.append((boosted, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]

    def retrieve(self, query: str, role_filter: str = None, top_k: int = 12,
                 resume_text: str = "") -> List[Chunk]:
        """Return the top_k most relevant chunks for the query using local
        TF-IDF + cosine similarity (no IBM credentials required).

        Scoring combines:
          - TF-IDF cosine similarity between query and each chunk
          - a role boost (chunks matching role_filter, or role-agnostic 'Generic' chunks)
          - a skill-overlap boost for technical_questions chunks whose question
            text mentions a skill actually present in the candidate's resume
        """
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix).flatten()
        return self._boosted_rank(sims, role_filter, resume_text, top_k)

    # ------------------------------------------------------------------
    # Semantic retrieval (IBM watsonx.ai embeddings)
    # ------------------------------------------------------------------
    def _load_embed_cache(self) -> dict:
        if os.path.exists(EMBED_CACHE_PATH):
            try:
                with open(EMBED_CACHE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_embed_cache(self, cache: dict):
        os.makedirs(os.path.dirname(EMBED_CACHE_PATH), exist_ok=True)
        with open(EMBED_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)

    def build_semantic_index(self, embedding_client, force: bool = False) -> None:
        """Embeds every knowledge-base chunk via IBM watsonx.ai and stores
        the vectors in-memory (self.semantic_matrix), so retrieve_semantic()
        can run cosine similarity against them.

        Results are cached on disk per (kb_fingerprint, model_id) so this
        only calls out to IBM once per knowledge-base version / model
        choice, not on every app restart.
        """
        cache_key = f"{self._kb_fingerprint}:{embedding_client.model_id}"
        cache = self._load_embed_cache()

        if not force and cache.get("key") == cache_key and cache.get("vectors"):
            self.semantic_matrix = cache["vectors"]
            self.semantic_model_id = embedding_client.model_id
            return

        texts = [c.text for c in self.chunks]
        vectors = embedding_client.embed(texts)
        self.semantic_matrix = vectors
        self.semantic_model_id = embedding_client.model_id
        self._save_embed_cache({"key": cache_key, "vectors": vectors})

    def retrieve_semantic(self, query: str, embedding_client, role_filter: str = None,
                           top_k: int = 12, resume_text: str = "") -> List[Chunk]:
        """Same ranking/boost logic as retrieve(), but the base similarity
        score comes from IBM watsonx.ai embeddings instead of local TF-IDF.
        Requires build_semantic_index() to have been called first."""
        if self.semantic_matrix is None:
            self.build_semantic_index(embedding_client)

        query_vec = embedding_client.embed_query(query)
        sims = cosine_similarity([query_vec], self.semantic_matrix).flatten()
        return self._boosted_rank(sims, role_filter, resume_text, top_k)

    # ------------------------------------------------------------------
    # Role matching
    # ------------------------------------------------------------------
    def match_role(self, free_text: str) -> str:
        """Best-effort match of free-text (job title and/or resume) to a known role.
        Combines alias matching with skill-taxonomy overlap, weighting skill
        matches higher since they are more specific signals than a job title.
        """
        normalized_text = _normalize(free_text)
        roles = self.kb.get("roles", {})

        best_role, best_score = None, 0.0
        for role_name, role_data in roles.items():
            alias_score = sum(1 for a in role_data.get("aliases", []) + [role_name.lower()]
                               if a.lower() in normalized_text)
            core_skills = role_data.get("core_skills", [])
            nice_skills = role_data.get("nice_to_have_skills", [])
            skill_score = sum(1.5 for s in core_skills if _skill_in_text(s, normalized_text))
            skill_score += sum(0.75 for s in nice_skills if _skill_in_text(s, normalized_text))

            total = alias_score + skill_score
            if total > best_score:
                best_score, best_role = total, role_name

        return best_role or "Software Engineer"  # sensible default

    # ------------------------------------------------------------------
    # Resume -> skill gap analysis
    # ------------------------------------------------------------------
    def analyze_resume(self, resume_text: str, role: str) -> SkillMatch:
        """Compares resume/job-title text against a role's skill taxonomy and
        returns matched core skills, missing core skills, matched nice-to-have
        skills, and an overall match percentage (based on core skills)."""
        role_data = self.kb.get("roles", {}).get(role, {})
        core_skills = role_data.get("core_skills", [])
        nice_skills = role_data.get("nice_to_have_skills", [])

        normalized_resume = _normalize(resume_text)

        matched_core = [s for s in core_skills if _skill_in_text(s, normalized_resume)]
        missing_core = [s for s in core_skills if s not in matched_core]
        matched_nice = [s for s in nice_skills if _skill_in_text(s, normalized_resume)]

        match_pct = (len(matched_core) / len(core_skills) * 100) if core_skills else 0.0

        return SkillMatch(
            role=role,
            matched_core=matched_core,
            missing_core=missing_core,
            matched_nice_to_have=matched_nice,
            match_percentage=round(match_pct, 1),
        )

    def list_roles(self) -> List[str]:
        return list(self.kb.get("roles", {}).keys())

    def get_role_skills(self, role: str) -> Dict[str, List[str]]:
        role_data = self.kb.get("roles", {}).get(role, {})
        return {
            "core_skills": role_data.get("core_skills", []),
            "nice_to_have_skills": role_data.get("nice_to_have_skills", []),
        }

    def get_mock_interview_questions(self, role: str, level: str,
                                      num_technical: int = 5, num_behavioral: int = 4,
                                      resume_text: str = "") -> List[Dict[str, Any]]:
        """Builds a structured list of interview questions for the interactive
        mock interview mode, drawn directly from the knowledge base (not
        LLM-generated), so the flow is deterministic and doesn't require an
        extra API call per question. Prioritizes questions at the candidate's
        level, then falls back to adjacent levels if not enough exist, and
        favors technical questions touching skills present in the resume.
        """
        role_data = self.kb.get("roles", {}).get(role, {})
        normalized_resume = _normalize(resume_text) if resume_text else ""

        tech_pool = list(role_data.get("technical_questions", []))

        def level_rank(q_level: str) -> int:
            order = ["Entry", "Mid", "Senior"]
            try:
                target_idx = order.index(level)
                return abs(order.index(q_level) - target_idx)
            except ValueError:
                return 1

        def skill_hits(q: Dict[str, Any]) -> int:
            if not normalized_resume:
                return 0
            blob = (q.get("question", "") + " " + q.get("model_answer", "")).lower()
            return sum(1 for s in role_data.get("core_skills", []) if s.lower() in blob and s.lower() in normalized_resume)

        tech_pool.sort(key=lambda q: (level_rank(q["level"]), -skill_hits(q)))
        selected_tech = tech_pool[:num_technical]

        behavioral_pool = list(role_data.get("behavioral_questions", []))
        generic_behavioral = self.kb.get("generic_behavioral_bank", {}).get("questions", [])
        combined_behavioral = behavioral_pool + generic_behavioral
        selected_behavioral = combined_behavioral[:num_behavioral]

        questions = []
        for q in selected_tech:
            questions.append({
                "type": "technical",
                "question": q["question"],
                "model_answer": q["model_answer"],
                "tips": q.get("tips", ""),
                "level": q["level"],
            })
        for q in selected_behavioral:
            questions.append({
                "type": "behavioral",
                "question": q,
                "model_answer": "",  # evaluated against STAR criteria, not a fixed answer
                "tips": self.kb.get("generic_behavioral_bank", {}).get("star_method_guide", ""),
                "level": "Any",
            })

        return questions

    # --- Extension point -------------------------------------------------
    @classmethod
    def from_external_source(cls, *args, **kwargs):
        """
        Placeholder for swapping in a live retrieval source (e.g., scraping
        recruitment portals like LinkedIn/Glassdoor, or querying a hosted
        vector DB populated from company interview databases). Implement
        this method to fetch fresh documents, chunk them, and return a
        Retriever instance built the same way as __init__.
        """
        raise NotImplementedError(
            "Plug in a live data source here (recruitment portal APIs, "
            "web scraping pipeline, or a hosted vector DB) for production use."
        )


def format_context(chunks: List[Chunk]) -> str:
    """Turn retrieved chunks into a readable context block for the LLM prompt."""
    lines = []
    for c in chunks:
        if c.section == "technical_questions":
            q = c.payload
            lines.append(
                f"[{c.role} | {c.level} | Technical] Q: {q['question']}\n"
                f"Model Answer: {q['model_answer']}\nTip: {q.get('tips','')}"
            )
        elif c.section == "behavioral_questions":
            lines.append(f"[{c.role} | Behavioral] Q: {c.payload.get('question')}")
        elif c.section == "industry_expectations":
            lines.append(f"[{c.role} | Industry Expectations] {c.payload.get('industry_expectations')}")
        elif c.section == "hr_guidelines":
            for k, v in c.payload.items():
                lines.append(f"[HR Guideline: {k.replace('_',' ')}] {v}")
    return "\n\n".join(lines)
