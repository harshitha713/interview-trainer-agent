# 🎯 Interview Trainer Agent (RAG + IBM watsonx.ai)

**Problem Statement No. 22** — An agentic, RAG-powered Interview Trainer that generates tailored
interview question sets, model answers, and preparation strategies based on a user's **name,
experience level, and job role**, and now runs a fully interactive, AI-scored mock interview with
a persistent progress dashboard.

This project follows the "**without Orchestrate**" path from the session guidance: it talks
directly to a watsonx.ai foundation model using your **Project ID, Regional URL, API Key, and
Model ID** (e.g. `ibm/granite-4-h-small`), with a Streamlit front end.

---

## ✅ Evaluation criteria — an honest self-assessment

Rather than just claim this project meets every rubric point, here's specifically what's true and
what its real limits are, so reviewers (and we) aren't surprised by anything in the code.

**1. Usage of IBM Cloud Platform**
IBM watsonx.ai is used for **two** stages now, not one:
- **Generation** (always): `watsonx_client.py` → `WatsonxGraniteClient` calls
  `ModelInference.generate_text()` for the prep pack, per-answer evaluation, and final report.
- **Retrieval** (optional, toggle in the sidebar): `WatsonxEmbeddingClient` embeds the knowledge
  base and the user's query via a watsonx.ai embedding model (default
  `ibm/slate-125m-english-rtrvr`), and `rag_engine.py`'s `retrieve_semantic()` ranks chunks by
  cosine similarity over those IBM-generated vectors — this is real semantic RAG running on IBM's
  platform, not just an LLM call at the end of a local pipeline.
- Retrieval **still defaults to local TF-IDF** when no watsonx credentials are present, so the app
  remains fully runnable/demoable without any cloud dependency. This is a deliberate, disclosed
  design choice, not a gap being hidden.
- Not used: watsonx Orchestrate/AutoAI (explicitly optional per the session guidance), Cloud
  Object Storage, Watson Discovery. Adding COS to store the knowledge base and user-uploaded
  resumes is the most natural next IBM-service addition — see *Future Scope*.

**2. Scalability & Genuinity/Innovativeness**
- Genuine, if modest, innovation: resume-skill-overlap-boosted retrieval (a resume mentioning
  "Docker, Kubernetes, CI/CD" pulls different technical questions than one mentioning "React, CSS,
  accessibility," even for the same job title), plus the semantic-vs-TF-IDF dual retrieval mode.
- Scalability is now real but modest: session history persists in SQLite (`storage.py`) rather
  than only in browser memory, and the embeddings index is cached to disk so IBM's API is called
  once per knowledge-base version, not per request. For genuine multi-instance production scale,
  SQLite and the local JSON knowledge base are still the ceiling — see *Future Scope* for the
  Postgres/Milvus swap path, which the code is already structured to support without touching
  `app.py`.
- The underlying idea — an AI mock-interview coach — is a well-populated category (Pramp, Big
  Interview, Interviewing.io, and every general-purpose chatbot). We're not claiming category-level
  novelty, only specific implementation choices above.

**3. Contribution / Beneficial to Society**
Free-to-run interview prep lowers a real access barrier for candidates who can't afford human
coaching. Current scope is narrower than "beneficial to society" broadly: 8 job families, English
only, text-only input/output, no accessibility testing done. Honest framing: *meaningful potential
benefit for a specific population*, not a proven-at-scale social impact claim.

**4. Readiness for Deployment**
- **Fixed:** sidebar-entered watsonx credentials previously leaked across concurrent users on a
  shared deployment (written to process-global `os.environ`). They're now kept in
  `st.session_state`, which Streamlit scopes per browser session — see `watsonx_client.py` and the
  sidebar code in `app.py` for the exact fix.
- **Added:** `Dockerfile`, `.streamlit/config.toml`, and a `Procfile` so this deploys cleanly to
  IBM Code Engine, Streamlit Community Cloud, or any container/PaaS host without extra setup.
- **Still missing** for a real production deployment: user authentication (right now "identity" is
  just a typed name — two different people typing "Priya Sharma" share history), HTTPS/session
  security hardening beyond Streamlit's defaults, and load testing. Fine for a coursework demo or
  single-team internal tool; not yet fine for a public multi-tenant product.

**5. Commercial & Market Viability**
No monetization model or defined paying customer segment is built into this project, and none is
invented here just to check a box — see *Market Viability* below for the honest version of that
argument (who might plausibly pay, and the real competition).

**6. Future Scope**
Concrete and credible, not just "more AI" — see the dedicated section below.

---

## How it works (Architecture)

```
 ┌──────────────────────────┐     ┌───────────────────────────────────┐     ┌───────────────────────────┐
 │  Streamlit Dashboard UI   │     │           RAG Retriever            │     │   IBM watsonx.ai            │
 │  (app.py) — 4 tabs:       │────▶│           (rag_engine.py)          │────▶│   (watsonx_client.py)       │
 │  Setup · Prep Pack ·      │     │  Mode A: local TF-IDF + skill-      │     │   • ModelInference           │
 │  Mock Interview ·         │     │  overlap boost (no IBM creds        │     │     .generate_text()         │
 │  Progress Dashboard       │     │  needed, always available)         │     │   • Embeddings                │
 │                            │     │  Mode B: IBM watsonx embeddings    │────▶│     .embed_documents/query() │
 │                            │     │  + cosine similarity (toggle in    │     │   session-scoped credentials │
 │                            │     │  sidebar, cached to disk)          │     │   (no os.environ leakage)    │
 └──────────────┬─────────────┘     └──────────────────┬──────────────────┘     └───────────────────────────┘
                │                                       │
                ▼                                       ▼
     data/app.db (SQLite)                   data/knowledge_base.json  +  data/embeddings_cache.json
   session history, scores,                 (role-specific Qs, model answers, behavioral scenarios,
   persisted across restarts                industry expectations, HR guidelines, skills taxonomy)
```

1. **Retrieval (RAG):** `rag_engine.py` chunks a curated local knowledge base covering 8 job
   families (Software Engineer, Data Scientist, Data Analyst, Product Manager, HR/Recruiter,
   DevOps Engineer, Marketing, Finance) — each with leveled technical questions + model answers,
   behavioral/STAR scenarios, industry interview-format expectations, HR guidelines by experience
   level, and a **core / nice-to-have skills taxonomy**. Two retrieval modes share the same
   role/skill-overlap boosting logic:
   - **Local TF-IDF** (bigrams + cosine similarity) — default, offline, no IBM credentials needed.
   - **IBM watsonx semantic retrieval** — toggle on in the sidebar once credentials are entered;
     embeds every chunk via a watsonx.ai embedding model, caches the vectors to disk keyed by
     knowledge-base version + model ID, and ranks by cosine similarity over those vectors.
2. **Resume-to-skill matching:** `Retriever.analyze_resume()` compares resume/job-title text
   against the target role's skill taxonomy (whole-word/phrase matching to avoid false positives)
   and returns matched core skills, missing core skills, matched bonus skills, and a coverage
   percentage — shown as a skill-gap dashboard in the Setup tab. `Retriever.match_role()` also
   uses skill overlap (weighted above alias/title matching) to infer the right role from a resume
   even if the user didn't pick one explicitly.
3. **Augmentation:** `prompts.py` assembles the retrieved context + the user's profile into a
   structured prompt for the full prep pack, plus separate prompts for **per-answer evaluation**
   and an **overall mock-interview performance report**.
4. **Generation:** `watsonx_client.py` sends whichever prompt is passed to your configured
   watsonx.ai foundation model via `generate()`. Credentials are passed explicitly per call from
   `st.session_state` (per-browser-session), not read from process-global environment variables,
   so one user's API key can't leak into another concurrent user's session.
5. **Persistence:** `storage.py` — a small SQLite layer — saves every completed mock interview
   session (score, per-question answers/evaluations, skill match %) so the Progress Dashboard can
   show a trend across sessions and app restarts, not just the current browser tab.
6. **UI:** `app.py` is a 4-tab Streamlit dashboard:
   - **Setup & Resume Match** — profile input (name, level, role, resume paste/upload) + a live
     skill-gap panel (coverage %, matched/missing skill badges).
   - **Prep Pack** — the full RAG-generated prep pack, skill-aware, with the retrieval mode used
     (TF-IDF or IBM semantic) shown transparently.
   - **Mock Interview** — an interactive, question-by-question flow: one question at a time
     (pulled deterministically from the knowledge base, prioritized by experience level and
     resume skill overlap), a text box to answer, and instant AI evaluation (score /10, strengths,
     areas to improve, a stronger suggested answer) after each submission.
   - **Progress Dashboard** — current-session scores plus a **persisted cross-session trend line**
     (average score over your last 20 saved sessions), per-question and per-type (technical vs
     behavioral) bar charts, strongest/weakest answers, and a generated overall performance report.

> **Note on data sourcing:** The knowledge base ships as a curated local JSON file. Retrieval
> against it runs either fully offline (TF-IDF) or via IBM watsonx embeddings (semantic mode) —
> either way, no live scraping of external sites happens in this codebase.
> `Retriever.from_external_source()` in `rag_engine.py` is a clearly marked extension point for
> wiring in live ingestion from recruitment portals, professional networks, or company interview
> databases in a production version; that's future scope, not something this build claims to do.

---

## Market Viability (honest version)

**Who might plausibly pay:** not individual job seekers competing with free ChatGPT usage — that
market is saturated and price-sensitive. More plausible: **college placement cells / bootcamps /
career centers** licensing this as a batch prep tool for their students (one institutional buyer,
many end users), where the resume-skill-gap dashboard and persisted progress-over-time tracking
are actual selling points over a generic chatbot, because a career counselor can see a cohort's
aggregate skill gaps.

**Real competition:** Pramp and Interviewing.io (live peer/expert mock interviews — different
mechanism, higher trust), Big Interview (structured video-based practice, established curriculum),
and free general-purpose LLM chats (zero switching cost, the actual default competitor). This
project's differentiation — resume-aware question selection + a knowledge base grounded specifically
in role-level technical/behavioral expectations rather than a generic prompt — is real but not yet
strong enough to win on its own; it would need the institutional-buyer angle or a much larger,
continuously-updated question bank to be commercially defensible.

**What would need to be true to charge money:** more roles/industries, verified quality of the
knowledge base content (currently a curated-by-us JSON file, not sourced from real hiring data),
and either the institutional-licensing angle above or a genuinely differentiated feature (e.g. live
voice interviews, described below) that a free chatbot can't easily replicate.

---

## Future Scope

Ranked by how directly each strengthens a currently-weak criterion:

1. **Voice-based mock interviews** (IBM Watson Speech-to-Text / Text-to-Speech) — turns typed
   answers into spoken ones, closer to a real interview and a genuine differentiator vs. generic
   chatbots. Highest-impact addition for both innovation and commercial defensibility.
2. **Hosted vector DB + live ingestion** — swap the local JSON + disk-cached embeddings for a
   hosted store (Milvus on IBM Cloud, or Elasticsearch) fed by a real ingestion pipeline
   (recruitment-portal APIs, company-published interview guides with permission), replacing
   `Retriever.from_external_source()`'s current stub. Directly addresses the scalability gap.
3. **Postgres/Cloudant instead of SQLite** for session history once concurrent multi-instance
   deployment is needed — `storage.py`'s function signatures are already written so this is a
   backend swap, not an `app.py` rewrite.
4. **User accounts** (even lightweight email-based auth) instead of matching history by typed
   name, so progress tracking is actually tied to one real person.
5. **More roles, more languages** — the knowledge base schema already generalizes; it's a content
   scaling problem, not an architecture change.
6. **IBM Cloud Object Storage** for resume uploads and knowledge-base versioning, replacing local
   file paths — a natural fit alongside the watsonx.ai usage already in place.

---

## Setup

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure IBM watsonx.ai credentials
Copy `.env.example` to `.env` and fill in your details from IBM Cloud Lite:

```bash
cp .env.example .env
```

You need, from your watsonx.ai project (**cloud.ibm.com → watsonx.ai → your project → Manage**):
- `WATSONX_APIKEY` — IBM Cloud API key (IAM → API keys)
- `WATSONX_URL` — your region's endpoint (e.g. `https://us-south.ml.cloud.ibm.com`)
- `WATSONX_PROJECT_ID` — your Project ID
- `WATSONX_MODEL_ID` — any model available in your region, e.g. `ibm/granite-4-h-small`.
  If Granite isn't available in your region, use another available model
  (e.g. `meta-llama/llama-3-3-70b-instruct`, `mistralai/mistral-large`).
- `WATSONX_EMBED_MODEL_ID` *(optional)* — e.g. `ibm/slate-125m-english-rtrvr`, only needed if you
  want to enable the semantic retrieval toggle instead of the default local TF-IDF retrieval.

Alternatively, skip the `.env` file and paste these values directly into the **sidebar** when the
app is running — this is actually the primary supported path (each browser session keeps its own
credentials in `st.session_state`, never written to shared environment variables).

### 3. Run the app
```bash
streamlit run app.py
```
Open the local URL Streamlit prints (typically `http://localhost:8501`).

---

## Deployment (for your live/GitHub link submission)

**Option A — Streamlit Community Cloud (fastest, free):**
1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo, set `app.py` as the entry point.
3. In the app's **Secrets** settings, you *can* set `WATSONX_APIKEY` etc. as a local-dev-style
   fallback, but the intended flow is for each visitor to paste their own credentials in the
   sidebar, since those never leave their session.
4. Deploy — you'll get a public `*.streamlit.app` link to submit.
   Note: Streamlit Community Cloud's filesystem is ephemeral, so `data/app.db` (session history)
   resets on redeploy there — fine for a demo, not for production history retention.

**Option B — IBM Code Engine (Docker):**
```bash
docker build -t interview-trainer-agent .
docker run -p 8501:8501 --env-file .env interview-trainer-agent
```
Push the image to IBM Container Registry and deploy as a Code Engine application. Mount the
`/app/data` volume (declared in the `Dockerfile`) to persistent storage if you want session
history to survive redeploys.

**Option C — GitHub link only:** if a live deployment isn't required, simply share the GitHub repo
link with clear setup instructions (this README).

---

## Project structure
```
interview-trainer-agent/
├── app.py                    # Streamlit dashboard (4 tabs, mock interview, charts, history)
├── rag_engine.py              # Retrieval (TF-IDF + IBM semantic) + skill-gap analysis + role matching
├── prompts.py                  # Prompt construction: prep pack, evaluation, final report
├── watsonx_client.py           # IBM watsonx.ai generation + embeddings clients (session-scoped creds)
├── storage.py                  # SQLite-backed session history persistence
├── data/
│   ├── knowledge_base.json     # Interview Q&A / guidelines / per-role skills taxonomy
│   ├── embeddings_cache.json   # (generated) cached watsonx embedding vectors — gitignored
│   └── app.db                  # (generated) session history — gitignored
├── Dockerfile
├── Procfile
├── .streamlit/config.toml
├── requirements.txt
├── .env.example
└── README.md
```
