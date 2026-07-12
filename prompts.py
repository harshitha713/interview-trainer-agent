"""
prompts.py
-----------
Builds the RAG-augmented prompt sent to the watsonx Granite model,
combining the user's profile with retrieved knowledge base context.
"""

SYSTEM_INSTRUCTIONS = """You are an expert Interview Trainer Agent. You help candidates prepare
for job interviews by producing a tailored, well-structured interview
preparation pack grounded in the CONTEXT provided below (retrieved from
a curated interview knowledge base of role-specific questions, industry
expectations, and HR guidelines).

Rules:
- Base your questions and advice primarily on the retrieved CONTEXT, adapting
  it to the candidate's stated experience level and resume/job title.
- Always include BOTH technical and behavioral/soft-skill questions, unless
  the user explicitly asked for only one type.
- For each technical question, include a concise model answer and one
  improvement tip.
- For each behavioral question, briefly note what a strong answer should
  emphasize (using the STAR method where relevant).
- Keep the tone encouraging and practical, like a supportive coach.
- Output must be well-organized Markdown with clear headings.
"""


def build_prep_prompt(name: str, experience_level: str, job_role: str,
                       resume_or_title: str, context: str,
                       focus: str = "both", num_technical: int = 5,
                       num_behavioral: int = 4) -> str:
    focus_instruction = {
        "both": "Include both technical and behavioral/soft-skill questions.",
        "technical": "Focus primarily on technical questions, with 1-2 behavioral questions at the end.",
        "behavioral": "Focus primarily on behavioral/soft-skill questions, with 1-2 technical questions at the end.",
    }.get(focus, "Include both technical and behavioral/soft-skill questions.")

    prompt = f"""{SYSTEM_INSTRUCTIONS}

CONTEXT (retrieved from interview knowledge base):
---
{context}
---

CANDIDATE PROFILE:
- Name: {name}
- Target Job Role: {job_role}
- Experience Level: {experience_level}
- Resume summary / job title provided by candidate: {resume_or_title}

TASK:
{focus_instruction}
Generate a personalized interview preparation pack for {name} with the following Markdown sections:

## 1. Quick Profile Summary
A 2-3 sentence summary of how you're tailoring this prep pack to their experience level and role.

## 2. Technical Interview Questions ({num_technical} questions)
For each: the question, a concise model answer, and one improvement tip.

## 3. Behavioral / Soft-Skill Questions ({num_behavioral} questions)
For each: the question and what a strong STAR-method answer should emphasize.

## 4. Industry Expectations & Interview Format
A short paragraph on what interview rounds/format to expect for this role and level.

## 5. Top 5 Preparation Tips
Concrete, actionable tips personalized to the candidate's experience level.

Respond with the Markdown pack only, no preamble before section 1.
"""
    return prompt


def build_retrieval_query(job_role: str, experience_level: str, resume_or_title: str) -> str:
    """Builds the query string used to retrieve relevant knowledge base chunks."""
    return f"{job_role} {experience_level} level interview questions {resume_or_title}"


EVALUATION_SYSTEM_INSTRUCTIONS = """You are an expert Interview Coach evaluating a candidate's spoken/typed
answer during a mock interview. Be honest, specific, and constructive -
like a supportive but rigorous coach, not a generic cheerleader.
"""


def build_evaluation_prompt(name: str, job_role: str, experience_level: str,
                             question: str, question_type: str,
                             reference_answer: str, candidate_answer: str) -> str:
    """Builds a prompt asking the model to score and give feedback on a
    single candidate answer during the interactive mock interview.

    The response format is intentionally fixed so the UI can parse out the
    numeric score for the dashboard while still rendering the rest as
    Markdown feedback.
    """
    reference_block = (
        f"Reference model answer (technical question): {reference_answer}"
        if question_type == "technical" and reference_answer
        else "This is a behavioral question - evaluate using the STAR method "
             "(Situation, Task, Action, Result): did the candidate give concrete "
             "context, clearly state their own actions, and quantify the result?"
    )

    prompt = f"""{EVALUATION_SYSTEM_INSTRUCTIONS}

CANDIDATE: {name} | Target Role: {job_role} | Experience Level: {experience_level}

INTERVIEW QUESTION ({question_type}): {question}

{reference_block}

CANDIDATE'S ANSWER:
\"\"\"{candidate_answer}\"\"\"

Evaluate the candidate's answer and respond in EXACTLY this Markdown format:

### Score: X/10

### Strengths
- (1-3 bullet points on what the candidate did well)

### Areas to Improve
- (1-3 specific, actionable bullet points)

### Suggested Stronger Answer
(A brief 2-4 sentence example of how to strengthen this specific answer, building on what the candidate already said rather than a generic textbook answer)

Do not include any text before "### Score:" or after the final section.
"""
    return prompt


def build_final_report_prompt(name: str, job_role: str, experience_level: str,
                               qa_summary: str, average_score: float) -> str:
    """Builds a prompt for an overall mock-interview performance summary
    after the candidate has answered all questions in a session.
    """
    prompt = f"""{EVALUATION_SYSTEM_INSTRUCTIONS}

Below is a completed mock interview session for {name}, applying for {job_role}
({experience_level}). Their average score across all questions was {average_score}/10.

SESSION SUMMARY (question, type, score, and brief notes for each answer):
{qa_summary}

Write a short overall performance report in Markdown with these sections:

## Overall Assessment
(2-3 sentences on overall readiness for real interviews at this level)

## Recurring Strengths
- (bullet points of patterns that showed up positively across multiple answers)

## Recurring Gaps to Address
- (bullet points of patterns that showed up negatively across multiple answers)

## Recommended Next Steps
- (3 concrete, prioritized actions before their real interview)

Keep it concise and encouraging but honest.
"""
    return prompt

