"""
app.py
-------
Streamlit front-end for the Interview Trainer Agent — a professional,
multi-tab dashboard covering:

  1. Setup & Resume Match  — profile input + resume-to-skill gap analysis
  2. Prep Pack             — full RAG-generated interview prep pack
  3. Mock Interview         — interactive question-by-question Q&A with
                              AI evaluation and scoring
  4. Progress Dashboard     — session performance summary + final report

The IBM watsonx.ai integration (watsonx_client.py) is used exactly as
originally structured — only new prompts are passed to its existing
`generate()` method. No changes were made to that file.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import io
import re
import statistics
import streamlit as st
from dotenv import load_dotenv

from rag_engine import Retriever, format_context
from prompts import (
    build_prep_prompt,
    build_retrieval_query,
    build_evaluation_prompt,
    build_final_report_prompt,
)
from watsonx_client import WatsonxGraniteClient, WatsonxEmbeddingClient, WatsonxNotConfigured
import storage

load_dotenv()

st.set_page_config(
    page_title="Interview Trainer Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Theming / CSS
# ---------------------------------------------------------------------
def inject_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

        :root {
            /* Confidence Indigo (primary) + Highlighter Amber (accent) —
               a deliberate departure from the generic warm-cream/terracotta
               and near-black/neon palettes. IBM Plex typography ties the
               visual identity directly to the watsonx.ai stack underneath. */
            --itc-ink: #1F2937;
            --itc-ink-soft: #5B6B66;
            --itc-bg: #F2FBF3;
            --itc-surface: #FFFFFF;
            --itc-border: #DCEEE6;

            --itc-primary: #14B8A6;
            --itc-primary-deep: #0D9488;
            --itc-primary-light: #E3F7F3;
            --itc-accent: #8DC63F;
            --itc-accent-light: #EEF7DD;
            --itc-success: #0F9D6E;
            --itc-success-light: #E1F7EE;
            --itc-warning: #D97706;
            --itc-warning-light: #FFF1D6;
            --itc-danger: #E5484D;
            --itc-danger-light: #FDE8E8;
        }

        html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; color: var(--itc-ink); }
        .stApp {
            background: radial-gradient(circle at 8% 0%, #EAF9E4 0%, rgba(234,249,228,0) 45%),
                        radial-gradient(circle at 100% 12%, #DFF5EE 0%, rgba(223,245,238,0) 40%),
                        var(--itc-bg);
        }
        .block-container { padding-top: 1.5rem; max-width: 1180px; }

        h1, h2, h3, h4 { font-family: 'IBM Plex Sans', sans-serif; font-weight: 700; letter-spacing: -0.01em; }
        code, .itc-mono { font-family: 'IBM Plex Mono', monospace; }

        /* ---------------- Hero ---------------- */
        .itc-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(120deg, var(--itc-primary-deep) 0%, var(--itc-primary) 55%, var(--itc-accent) 100%);
            padding: 1.9rem 2.2rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 28px -12px rgba(13, 148, 136, 0.4);
        }
        .itc-hero::after {
            content: "";
            position: absolute;
            top: -60px; right: -60px;
            width: 220px; height: 220px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(141,198,63,0.4) 0%, rgba(141,198,63,0) 70%);
        }
        .itc-hero h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; position: relative; }
        .itc-hero p { margin: 0; opacity: 0.9; font-size: 0.96rem; position: relative; max-width: 640px; }
        .itc-hero .itc-hero-tag {
            display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
            letter-spacing: 0.09em; text-transform: uppercase; color: #F3FFE0;
            background: rgba(141,198,63,0.22); border: 1px solid rgba(141,198,63,0.5);
            padding: 0.2rem 0.6rem; border-radius: 999px; margin-bottom: 0.7rem; position: relative;
        }
        .itc-hero-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
        .itc-hero-icon {
            position: relative; font-size: 3.4rem; flex-shrink: 0;
            width: 88px; height: 88px; display: flex; align-items: center; justify-content: center;
            background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25);
            border-radius: 22px; backdrop-filter: blur(2px);
        }
        @media (max-width: 700px) { .itc-hero-icon { display: none; } }

        /* ---------------- Pill tabs ---------------- */
        [data-baseweb="tab-list"] {
            gap: 8px; border-bottom: none;
            padding: 5px; background: var(--itc-surface); border-radius: 14px;
            border: 1px solid var(--itc-border); margin-bottom: 0.4rem;
        }
        [data-baseweb="tab-list"] button {
            font-family: 'IBM Plex Sans', sans-serif; font-weight: 600; font-size: 0.92rem;
            border-radius: 10px !important; padding: 0.55rem 1.1rem !important;
            background: transparent; border: none;
            color: var(--itc-ink-soft);
            transition: background 0.15s ease, color 0.15s ease;
        }
        [data-baseweb="tab-list"] button:hover {
            background: var(--itc-primary-light); color: var(--itc-primary);
        }
        [data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #FFFFFF !important; background: var(--itc-primary) !important;
            box-shadow: 0 4px 12px -4px rgba(79,70,229,0.55);
        }
        [data-baseweb="tab-list"] button[aria-selected="true"] p { color: #FFFFFF !important; }
        [data-baseweb="tab-highlight"] { display: none; }
        [data-baseweb="tab-border"] { display: none; }

        /* ---------------- Cards / badges ---------------- */
        .itc-card {
            background: var(--itc-surface);
            border: 1px solid var(--itc-border);
            border-radius: 16px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 2px 10px rgba(23,26,43,0.05);
        }
        .itc-card h4, .itc-card .itc-card-title { margin-top: 0; }
        .itc-card-title {
            font-weight: 700; font-size: 1.02rem; color: var(--itc-ink);
            margin-bottom: 0.9rem; display: flex; align-items: center; gap: 0.5rem;
        }

        /* Real Streamlit bordered containers (st.container(border=True)) used
           for any card that needs to hold live widgets — CSS can't wrap widgets
           inside a hand-written <div> because each st.markdown() call renders
           its own isolated HTML fragment, so a manually-opened div always gets
           auto-closed empty before the next widget even mounts. */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--itc-surface);
            border: 1px solid var(--itc-border) !important;
            border-radius: 16px !important;
            box-shadow: 0 2px 10px rgba(23,26,43,0.05);
            margin-bottom: 1.4rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 16px; }

        /* ---------------- Section spacing ---------------- */
        .itc-section-gap { margin-top: 1.8rem; margin-bottom: 0.9rem; }
        hr { margin: 1.6rem 0 !important; border-color: var(--itc-border) !important; }

        /* ---------------- Sidebar IBM config summary ---------------- */
        .itc-connected-box {
            background: var(--itc-success-light);
            border: 1px solid #BFEAD9;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-top: 0.4rem;
        }
        .itc-connected-box .itc-connected-title {
            font-weight: 700; color: var(--itc-success); font-size: 0.92rem;
            display: flex; align-items: center; gap: 0.4rem; margin-bottom: 0.3rem;
        }
        .itc-connected-box .itc-connected-detail {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: var(--itc-ink-soft);
        }
        .itc-not-connected-box {
            background: var(--itc-bg);
            border: 1px dashed var(--itc-border);
            border-radius: 12px;
            padding: 0.75rem 1rem;
            margin-top: 0.4rem;
            font-size: 0.85rem;
            color: var(--itc-ink-soft);
        }

        /* ---------------- Dashboard stat cards ---------------- */
        .itc-stat-card {
            background: var(--itc-surface);
            border: 1px solid var(--itc-border);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(23,26,43,0.04);
            height: 100%;
        }
        .itc-stat-card .itc-stat-label {
            font-size: 0.8rem; color: var(--itc-ink-soft); font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.35rem;
        }
        .itc-stat-card .itc-stat-value {
            font-family: 'IBM Plex Mono', monospace; font-size: 1.7rem; font-weight: 700; color: var(--itc-primary);
        }
        .itc-stat-card .itc-stat-value.itc-stat-dim { color: var(--itc-ink-soft); opacity: 0.55; }
        .itc-stat-card .itc-stat-icon { font-size: 1.3rem; margin-bottom: 0.2rem; }
        .itc-preview-tag {
            display: inline-block; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;
            text-transform: uppercase; color: var(--itc-warning); background: var(--itc-warning-light);
            border: 1px solid #FFE1A0; padding: 0.15rem 0.55rem; border-radius: 999px; margin-bottom: 0.8rem;
        }

        /* ---------------- Footer ---------------- */
        .itc-footer {
            margin-top: 1rem;
            padding: 1.2rem 1.4rem;
            background: var(--itc-surface);
            border: 1px solid var(--itc-border);
            border-radius: 16px;
            text-align: center;
        }
        .itc-footer .itc-footer-label {
            font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
            color: var(--itc-ink-soft); margin-bottom: 0.6rem; font-weight: 600;
        }
        .itc-footer .itc-footer-pills { display: flex; justify-content: center; flex-wrap: wrap; gap: 0.5rem; }
        .itc-footer .itc-footer-pill {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; font-weight: 600;
            color: var(--itc-primary); background: var(--itc-primary-light);
            border: 1px solid #DCD8F7; padding: 0.3rem 0.75rem; border-radius: 999px;
        }

        .itc-badge {
            display: inline-block;
            font-family: 'IBM Plex Mono', monospace;
            padding: 0.28rem 0.7rem;
            border-radius: 7px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.15rem 0.35rem 0.15rem 0;
            border: 1px solid transparent;
        }
        .itc-badge-matched { background: var(--itc-accent-light); color: #4D7A16; border-color: #D2ECAE; }
        .itc-badge-missing { background: var(--itc-danger-light); color: var(--itc-danger); border-color: #F6C6C7; }
        .itc-badge-nice { background: var(--itc-primary-light); color: var(--itc-primary-deep); border-color: #BFEAE5; }

        .itc-qcard {
            border-left: 5px solid var(--itc-primary);
            background: var(--itc-primary-light);
            border-radius: 12px;
            padding: 1.05rem 1.3rem;
            margin-bottom: 0.8rem;
        }
        .itc-qcard.itc-qcard-behavioral { border-left-color: var(--itc-accent); background: var(--itc-accent-light); }
        .itc-qcard .qtype {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--itc-primary);
        }
        .itc-qcard.itc-qcard-behavioral .qtype { color: #4D7A16; }

        .itc-progress-label {
            font-size: 0.85rem;
            color: var(--itc-ink-soft);
            margin-bottom: 0.2rem;
        }

        /* ---------------- Confidence ring (signature score display) ---------------- */
        .itc-ring-wrap { display: flex; align-items: center; gap: 1.1rem; padding: 0.3rem 0; }
        .itc-ring-score { font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; fill: var(--itc-ink); }
        .itc-ring-label { font-size: 0.92rem; color: var(--itc-ink-soft); }
        .itc-ring-label strong { color: var(--itc-ink); display: block; font-size: 1.02rem; margin-bottom: 0.1rem; }

        /* ---------------- Streamlit widget restyling ---------------- */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px !important; font-weight: 600 !important;
            transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            background: var(--itc-primary) !important; border: none !important;
            box-shadow: 0 4px 12px -4px rgba(79,70,229,0.55);
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            background: var(--itc-primary-deep) !important;
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {
            background: var(--itc-surface) !important; color: var(--itc-primary) !important;
            border: 1px solid var(--itc-primary) !important;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {
            background: var(--itc-primary-light) !important; color: var(--itc-primary-deep) !important;
            border-color: var(--itc-primary-deep) !important;
        }
        button[data-testid="stBaseButton-header"] { color: var(--itc-primary) !important; }
        .stToggle [data-baseweb="toggle"] > div[aria-checked="true"] { background: var(--itc-primary) !important; }

        div[data-testid="stMetric"] {
            background: var(--itc-surface); border: 1px solid var(--itc-border);
            border-radius: 12px; padding: 0.7rem 0.9rem 0.5rem 0.9rem;
        }
        div[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: var(--itc-primary); }

        .stProgress > div > div > div { background: linear-gradient(90deg, var(--itc-primary), var(--itc-accent)) !important; }

        [data-testid="stSidebar"] { background: #FAFEFA; border-right: 1px solid var(--itc-border); }
    </style>
    """, unsafe_allow_html=True)


def render_confidence_ring(score: float, label: str, sublabel: str = "", size: int = 108) -> str:
    """Signature score visualization: an SVG progress ring instead of a
    flat number, used for average-score displays. Returns HTML for st.markdown."""
    pct = max(0.0, min(score / 10.0, 1.0))
    radius = (size / 2) - 10
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - pct)
    color = "#0F9D6E" if score >= 7.5 else ("#C87F0A" if score >= 5 else "#E5484D")
    cx = cy = size / 2
    sub_html = f'<div class="itc-ring-label" style="margin-top:2px;">{sublabel}</div>' if sublabel else ""
    return f"""
    <div class="itc-ring-wrap">
        <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">
            <circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="#E3E5F0" stroke-width="9"/>
            <circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{color}" stroke-width="9"
                    stroke-linecap="round" stroke-dasharray="{circumference:.1f}"
                    stroke-dashoffset="{offset:.1f}" transform="rotate(-90 {cx} {cy})"/>
            <text x="{cx}" y="{cy+6}" text-anchor="middle" class="itc-ring-score">{score:.1f}</text>
        </svg>
        <div>
            <div class="itc-ring-label"><strong>{label}</strong></div>
            {sub_html}
        </div>
    </div>
    """


def render_stat_card(icon: str, label: str, value: str, dim: bool = False) -> str:
    """A small metric card used on the Progress Dashboard (real or preview values)."""
    value_class = "itc-stat-value itc-stat-dim" if dim else "itc-stat-value"
    return f"""
    <div class="itc-stat-card">
        <div class="itc-stat-icon">{icon}</div>
        <div class="itc-stat-label">{label}</div>
        <div class="{value_class}">{value}</div>
    </div>
    """


inject_css()

# ---------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_retriever():
    return Retriever()


def extract_resume_text(uploaded_file) -> str:
    """Extract plain text from an uploaded resume (.txt or .pdf)."""
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            st.warning("PyPDF2 not installed — cannot parse PDF resumes. Run: pip install PyPDF2")
            return ""
        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    st.warning("Unsupported file type. Please upload a .txt or .pdf resume.")
    return ""


def parse_score(evaluation_text: str) -> float:
    """Extracts the numeric score from a '### Score: X/10' formatted evaluation."""
    match = re.search(r"score:\s*(\d+(?:\.\d+)?)\s*/\s*10", evaluation_text, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return 0.0
    return 0.0


def get_watsonx_client() -> WatsonxGraniteClient:
    """Builds the generation client from THIS tab's session_state creds —
    never from os.environ, so credentials stay scoped to one user's session
    even when the app is deployed for multiple concurrent users."""
    return WatsonxGraniteClient(
        api_key=st.session_state.get("wx_apikey"),
        url=st.session_state.get("wx_url"),
        project_id=st.session_state.get("wx_project_id"),
        model_id=st.session_state.get("wx_model_id"),
    )


def get_embedding_client() -> WatsonxEmbeddingClient:
    return WatsonxEmbeddingClient(
        api_key=st.session_state.get("wx_apikey"),
        url=st.session_state.get("wx_url"),
        project_id=st.session_state.get("wx_project_id"),
        model_id=st.session_state.get("wx_embed_model_id"),
    )


def score_color(score: float) -> str:
    if score >= 7.5:
        return "🟢"
    if score >= 5:
        return "🟡"
    return "🔴"


# ---------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------
def init_state():
    defaults = {
        "profile_ready": False,
        "name": "",
        "experience_level": "Mid-level (2-5 yrs)",
        "job_role": "",
        "resume_text": "",
        "matched_role": None,
        "skill_analysis": None,
        "prep_pack_md": None,
        "retrieved_context": None,
        "mock_questions": [],
        "mock_index": 0,
        "mock_answers": [],
        "mock_active": False,
        "mock_complete": False,
        "final_report_md": None,
        "session_persisted": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()
retriever = get_retriever()

LEVEL_MAP = {
    "Entry / Fresher (0-2 yrs)": "Entry",
    "Mid-level (2-5 yrs)": "Mid",
    "Senior (5+ yrs)": "Senior",
}

# ---------------------------------------------------------------------
# Sidebar: watsonx credentials + settings (kept structurally identical
# to the original integration — only styling around it changed)
# ---------------------------------------------------------------------
with st.sidebar:
    # Show a compact "connected" summary when credentials are already set,
    # and tuck the raw fields away in a collapsed expander either way — the
    # config only needs to be opened when the user wants to change it.
    _prev_apikey = st.session_state.get("wx_apikey", os.getenv("WATSONX_APIKEY", ""))
    _prev_url = st.session_state.get("wx_url", os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"))
    _prev_project = st.session_state.get("wx_project_id", os.getenv("WATSONX_PROJECT_ID", ""))
    _prev_model = st.session_state.get("wx_model_id", os.getenv("WATSONX_MODEL_ID", "ibm/granite-4-h-small"))
    _already_connected = bool(_prev_apikey and _prev_url and _prev_project)

    _region_label = (
        _prev_url.replace("https://", "").split(".")[0].replace("-", " ").upper()
        if _prev_url else "—"
    )

    with st.expander(
        "☁️ IBM watsonx.ai" if not _already_connected else f"☁️ IBM watsonx.ai — ✅ Connected",
        expanded=not _already_connected,
    ):
        st.caption(
            "Kept only in this browser tab's session state — never written to "
            "process-wide environment variables, so it can't leak to other "
            "users' sessions on a shared deployment."
        )

        apikey = st.text_input("API Key", value=_prev_apikey, type="password")
        url = st.text_input("Regional URL", value=_prev_url)
        project_id = st.text_input("Project ID", value=_prev_project)
        model_id = st.text_input("Model ID", value=_prev_model)

        # Session-scoped only (st.session_state is per browser tab). Deliberately
        # NOT written to os.environ, which is process-global and would leak
        # between concurrent users on a shared deployment.
        st.session_state["wx_apikey"] = apikey
        st.session_state["wx_url"] = url
        st.session_state["wx_project_id"] = project_id
        st.session_state["wx_model_id"] = model_id

        wx_creds_present = bool(apikey and url and project_id)
        if wx_creds_present:
            st.button("🔌 Connect", type="primary", use_container_width=True, disabled=True,
                       help="Credentials are picked up automatically once all fields are filled in.")

    apikey = st.session_state.get("wx_apikey", "")
    url = st.session_state.get("wx_url", "")
    project_id = st.session_state.get("wx_project_id", "")
    model_id = st.session_state.get("wx_model_id", "")
    wx_creds_present = bool(apikey and url and project_id)

    if wx_creds_present:
        st.markdown(f"""
        <div class="itc-connected-box">
            <div class="itc-connected-title">✅ Connected</div>
            <div class="itc-connected-detail">{model_id}</div>
            <div class="itc-connected-detail">{_region_label}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="itc-not-connected-box">
            Not connected yet — open <strong>☁️ IBM watsonx.ai</strong> above and add your credentials.
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🔎 Retrieval Mode")
    use_semantic = st.toggle(
        "Use IBM watsonx semantic retrieval",
        value=st.session_state.get("use_semantic", False),
        help=(
            "On: retrieval runs on IBM watsonx.ai embeddings (cosine similarity "
            "over embedded knowledge-base chunks) instead of local TF-IDF. "
            "Off, or if credentials aren't set: falls back automatically to "
            "the local TF-IDF retriever, which needs no IBM credentials."
        ),
        disabled=not wx_creds_present,
    )
    st.session_state["use_semantic"] = use_semantic
    if not wx_creds_present:
        st.caption("Enter watsonx credentials above to enable semantic retrieval.")
    embed_model_id = st.text_input(
        "Embedding Model ID", value=st.session_state.get("wx_embed_model_id", "ibm/slate-125m-english-rtrvr"),
        disabled=not (wx_creds_present and use_semantic),
    )
    st.session_state["wx_embed_model_id"] = embed_model_id

    st.divider()
    st.markdown("### 🧭 Prep Pack Settings")
    focus = st.radio(
        "Question focus",
        options=["both", "technical", "behavioral"],
        format_func=lambda x: {"both": "Technical + Behavioral", "technical": "Technical-heavy", "behavioral": "Behavioral-heavy"}[x],
    )
    num_technical = st.slider("Technical questions", 3, 8, 5)
    num_behavioral = st.slider("Behavioral questions", 2, 6, 4)

    st.divider()
    if st.session_state.mock_answers:
        avg = statistics.mean(a["score"] for a in st.session_state.mock_answers)
        st.metric("Mock interview avg score", f"{avg:.1f} / 10")
    st.caption("Powered by IBM watsonx.ai (Granite) + local RAG knowledge base.")

# ---------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------
st.markdown("""
<div class="itc-hero">
    <div class="itc-hero-row">
        <div>
            <span class="itc-hero-tag">IBM watsonx.ai · RAG-grounded</span>
            <h1>🎯 Interview Trainer Agent</h1>
            <p>Resume-matched question targeting · interactive AI-evaluated mock interviews · progress tracked over time</p>
        </div>
        <div class="itc-hero-icon">💼</div>
    </div>
</div>
""", unsafe_allow_html=True)

tab_setup, tab_pack, tab_mock, tab_dashboard = st.tabs([
    "👤 Setup & Resume Match", "📚 Prep Pack", "🎤 Mock Interview", "📊 Progress Dashboard"
])

# =======================================================================
# TAB 1 — Setup & Resume Match
# =======================================================================
with tab_setup:
    profile_card = st.container(border=True)
    with profile_card:
        st.markdown("**👤 Your Profile**")
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Your Name", value=st.session_state.name, placeholder="e.g., Priya Sharma")
            experience_level = st.selectbox(
                "Experience Level",
                list(LEVEL_MAP.keys()),
                index=list(LEVEL_MAP.keys()).index(st.session_state.experience_level),
            )
        with col2:
            role_options = retriever.list_roles() + ["Other (specify below)"]
            default_role_idx = role_options.index(st.session_state.job_role) if st.session_state.job_role in role_options else 0
            job_role_choice = st.selectbox("Target Job Role", role_options, index=default_role_idx)
            if job_role_choice == "Other (specify below)":
                job_role_choice = st.text_input("Specify your target job role", value="")

    st.markdown('<div class="itc-section-gap"></div>', unsafe_allow_html=True)

    resume_card = st.container(border=True)
    with resume_card:
        st.markdown("**📋 Resume Details**")
        rtab1, rtab2 = st.tabs(["📄 Paste Resume", "⬆️ Upload Resume"])
        resume_text = st.session_state.resume_text
        with rtab1:
            pasted = st.text_area(
                "Paste your resume summary or current job title",
                value=resume_text,
                placeholder="e.g., 'Backend developer with 3 years in Python/Django, SQL, REST APIs, Git...'",
                height=150,
            )
            if pasted:
                resume_text = pasted
        with rtab2:
            uploaded = st.file_uploader("Upload resume (.txt or .pdf)", type=["txt", "pdf"])
            if uploaded:
                extracted = extract_resume_text(uploaded)
                if extracted:
                    resume_text = extracted

        analyze = st.button("🔍 Analyze Profile & Match Skills", type="primary", use_container_width=True)

    if analyze:
        if not name.strip():
            st.error("Please enter your name.")
        elif not job_role_choice or not job_role_choice.strip():
            st.error("Please select or specify a target job role.")
        else:
            known_roles = retriever.list_roles()
            matched_role = job_role_choice if job_role_choice in known_roles else retriever.match_role(
                job_role_choice + " " + resume_text
            )
            skill_analysis = retriever.analyze_resume(resume_text or job_role_choice, matched_role)

            st.session_state.update({
                "profile_ready": True,
                "name": name,
                "experience_level": experience_level,
                "job_role": job_role_choice,
                "resume_text": resume_text,
                "matched_role": matched_role,
                "skill_analysis": skill_analysis,
                # reset downstream state since profile changed
                "prep_pack_md": None,
                "mock_questions": [],
                "mock_index": 0,
                "mock_answers": [],
                "mock_active": False,
                "mock_complete": False,
                "final_report_md": None,
            })

    if st.session_state.profile_ready and st.session_state.skill_analysis:
        sa = st.session_state.skill_analysis
        st.markdown('<div class="itc-section-gap"></div>', unsafe_allow_html=True)
        st.markdown(f"#### Resume Match: **{sa.role}**")

        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Core Skill Match", f"{sa.match_percentage:.0f}%")
        mcol2.metric("Core Skills Found", f"{len(sa.matched_core)}/{len(sa.matched_core) + len(sa.missing_core)}")
        mcol3.metric("Bonus Skills Found", f"{len(sa.matched_nice_to_have)}")

        st.progress(min(sa.match_percentage / 100, 1.0), text="Core skill coverage for this role")

        badges_card = st.container(border=True)
        with badges_card:
            st.markdown("**✅ Core skills detected in your resume**")
            if sa.matched_core:
                st.markdown("".join(f'<span class="itc-badge itc-badge-matched">{s}</span>' for s in sa.matched_core), unsafe_allow_html=True)
            else:
                st.caption("None detected yet — add more specific skill keywords to your resume text.")

            st.markdown("**⚠️ Core skills to highlight or develop**")
            if sa.missing_core:
                st.markdown("".join(f'<span class="itc-badge itc-badge-missing">{s}</span>' for s in sa.missing_core), unsafe_allow_html=True)
            else:
                st.caption("Great coverage — no core skill gaps detected!")

            if sa.matched_nice_to_have:
                st.markdown("**⭐ Bonus / nice-to-have skills found**")
                st.markdown("".join(f'<span class="itc-badge itc-badge-nice">{s}</span>' for s in sa.matched_nice_to_have), unsafe_allow_html=True)

        st.info("➡️ Head to the **Prep Pack** or **Mock Interview** tab to continue.")

# =======================================================================
# TAB 2 — Prep Pack
# =======================================================================
with tab_pack:
    if not st.session_state.profile_ready:
        st.warning("Complete your profile in the **Setup & Resume Match** tab first.")
    else:
        pack_card = st.container(border=True)
        with pack_card:
            st.markdown("**📚 Prep Pack Generator**")
            st.markdown(f"Generating for **{st.session_state.name}** · {st.session_state.matched_role} · {st.session_state.experience_level}")
            generate_pack = st.button("🚀 Generate My Interview Prep Pack", type="primary", use_container_width=True)

        if generate_pack:
            level_short = LEVEL_MAP.get(st.session_state.experience_level, "Mid")
            query = build_retrieval_query(st.session_state.matched_role, level_short,
                                           st.session_state.resume_text or st.session_state.job_role)
            wx_creds_present = bool(st.session_state.get("wx_apikey") and st.session_state.get("wx_url")
                                     and st.session_state.get("wx_project_id"))
            use_semantic_retrieval = st.session_state.get("use_semantic") and wx_creds_present

            if use_semantic_retrieval:
                try:
                    with st.spinner("🔎 Retrieving relevant interview content via IBM watsonx.ai embeddings..."):
                        embed_client = get_embedding_client()
                        chunks = retriever.retrieve_semantic(
                            query, embed_client, role_filter=st.session_state.matched_role, top_k=14,
                            resume_text=st.session_state.resume_text)
                    st.caption("🔗 Retrieval mode: IBM watsonx.ai semantic embeddings")
                except Exception as e:
                    st.warning(f"Semantic retrieval failed ({e}) — falling back to local TF-IDF retrieval.")
                    with st.spinner("🔎 Retrieving relevant interview content..."):
                        chunks = retriever.retrieve(query, role_filter=st.session_state.matched_role, top_k=14,
                                                     resume_text=st.session_state.resume_text)
            else:
                with st.spinner("🔎 Retrieving relevant interview content..."):
                    chunks = retriever.retrieve(query, role_filter=st.session_state.matched_role, top_k=14,
                                                 resume_text=st.session_state.resume_text)
                st.caption("🔗 Retrieval mode: local TF-IDF (enable watsonx semantic retrieval in the sidebar for IBM-embedding-powered retrieval)")

            context = format_context(chunks)
            st.session_state.retrieved_context = context

            prompt = build_prep_prompt(
                name=st.session_state.name,
                experience_level=st.session_state.experience_level,
                job_role=st.session_state.job_role,
                resume_or_title=st.session_state.resume_text or st.session_state.job_role,
                context=context,
                focus=focus,
                num_technical=num_technical,
                num_behavioral=num_behavioral,
            )

            try:
                with st.spinner("🤖 Generating your personalized prep pack via IBM watsonx.ai..."):
                    client = get_watsonx_client()
                    result = client.generate(prompt)
                st.session_state.prep_pack_md = result
            except WatsonxNotConfigured as e:
                st.error(f"⚠️ watsonx.ai is not configured: {e}")
                st.info("Fill in your API Key, Regional URL, Project ID, and Model ID in the sidebar.")
            except ImportError as e:
                st.error(f"⚠️ {e}")
            except Exception as e:
                st.error(f"⚠️ Generation failed: {e}")
                st.info("Common causes: invalid API key/project ID, the selected model isn't "
                         "available in your region, or the region URL is incorrect.")

        if st.session_state.retrieved_context:
            with st.expander("📚 Retrieved context used for grounding (RAG)"):
                st.text(st.session_state.retrieved_context)

        if st.session_state.prep_pack_md:
            st.markdown('<div class="itc-section-gap"></div>', unsafe_allow_html=True)
            st.success("Your interview prep pack is ready!")
            st.markdown(st.session_state.prep_pack_md)
            st.download_button(
                "⬇️ Download as Markdown",
                data=st.session_state.prep_pack_md,
                file_name=f"{st.session_state.name.replace(' ', '_')}_interview_prep_pack.md",
                mime="text/markdown",
            )

# =======================================================================
# TAB 3 — Mock Interview (interactive Q&A + evaluation)
# =======================================================================
with tab_mock:
    if not st.session_state.profile_ready:
        st.warning("Complete your profile in the **Setup & Resume Match** tab first.")
    else:
        if not st.session_state.mock_active and not st.session_state.mock_complete:
            mock_intro_card = st.container(border=True)
            with mock_intro_card:
                st.markdown("**🎤 Mock Interview**")
                st.markdown(
                    "Answer questions one at a time and get **instant AI-evaluated feedback** "
                    "(score, strengths, improvement tips) on each answer — grounded in the "
                    "retrieved knowledge base and your resume's matched skills."
                )
                start_clicked = st.button("🎬 Start Mock Interview", type="primary", use_container_width=True)
            if start_clicked:
                level_short = LEVEL_MAP.get(st.session_state.experience_level, "Mid")
                questions = retriever.get_mock_interview_questions(
                    role=st.session_state.matched_role,
                    level=level_short,
                    num_technical=num_technical,
                    num_behavioral=num_behavioral,
                    resume_text=st.session_state.resume_text,
                )
                st.session_state.mock_questions = questions
                st.session_state.mock_index = 0
                st.session_state.mock_answers = []
                st.session_state.mock_active = True
                st.session_state.mock_complete = False
                st.session_state.final_report_md = None
                st.session_state.session_persisted = False
                st.rerun()

        elif st.session_state.mock_active:
            questions = st.session_state.mock_questions
            idx = st.session_state.mock_index
            total = len(questions)

            st.progress(idx / total if total else 0, text=f"Question {min(idx+1, total)} of {total}")

            if idx < total:
                q = questions[idx]
                qcard_class = "itc-qcard itc-qcard-behavioral" if q["type"] == "behavioral" else "itc-qcard"
                st.markdown(f"""
                <div class="{qcard_class}">
                    <div class="qtype">{q['type']} · {q['level']}</div>
                    <div style="font-size:1.05rem; margin-top:0.3rem;">{q['question']}</div>
                </div>
                """, unsafe_allow_html=True)

                answer = st.text_area("Your answer", key=f"answer_{idx}", height=150,
                                       placeholder="Type your answer as you would say it in the interview...")

                submit_col, skip_col = st.columns([3, 1])
                with submit_col:
                    submit = st.button("✅ Submit Answer for Evaluation", type="primary", use_container_width=True, key=f"submit_{idx}")
                with skip_col:
                    skip = st.button("⏭️ Skip", use_container_width=True, key=f"skip_{idx}")

                if submit:
                    if not answer.strip():
                        st.error("Please type an answer before submitting (or use Skip).")
                    else:
                        prompt = build_evaluation_prompt(
                            name=st.session_state.name,
                            job_role=st.session_state.matched_role,
                            experience_level=st.session_state.experience_level,
                            question=q["question"],
                            question_type=q["type"],
                            reference_answer=q.get("model_answer", ""),
                            candidate_answer=answer,
                        )
                        try:
                            with st.spinner("🤖 Evaluating your answer via IBM watsonx.ai..."):
                                client = get_watsonx_client()
                                evaluation = client.generate(prompt)
                            score = parse_score(evaluation)
                            st.session_state.mock_answers.append({
                                "question": q["question"],
                                "type": q["type"],
                                "answer": answer,
                                "evaluation": evaluation,
                                "score": score,
                            })
                            st.session_state.mock_index += 1
                            st.rerun()
                        except WatsonxNotConfigured as e:
                            st.error(f"⚠️ watsonx.ai is not configured: {e}")
                            st.info("Fill in your API Key, Regional URL, Project ID, and Model ID in the sidebar.")
                        except ImportError as e:
                            st.error(f"⚠️ {e}")
                        except Exception as e:
                            st.error(f"⚠️ Evaluation failed: {e}")

                if skip:
                    st.session_state.mock_answers.append({
                        "question": q["question"], "type": q["type"],
                        "answer": "(skipped)", "evaluation": "_Skipped — not evaluated._", "score": 0.0,
                    })
                    st.session_state.mock_index += 1
                    st.rerun()

            if st.session_state.mock_answers:
                with st.expander(f"📝 Feedback so far ({len(st.session_state.mock_answers)} answered)", expanded=False):
                    for i, a in enumerate(st.session_state.mock_answers, 1):
                        st.markdown(f"**Q{i}. {a['question']}**  {score_color(a['score'])} `{a['score']}/10`")
                        st.markdown(a["evaluation"])
                        st.divider()

            if idx >= total:
                st.session_state.mock_active = False
                st.session_state.mock_complete = True
                st.rerun()

        elif st.session_state.mock_complete:
            st.success("🎉 Mock interview session complete!")
            answers = st.session_state.mock_answers
            scored = [a for a in answers if a["evaluation"] != "_Skipped — not evaluated._"]

            if scored:
                avg_score = statistics.mean(a["score"] for a in scored)
                rcol, c2, c3 = st.columns([1.3, 1, 1])
                with rcol:
                    st.markdown(
                        render_confidence_ring(avg_score, "Average Score", f"{len(scored)}/{len(answers)} answered"),
                        unsafe_allow_html=True,
                    )
                c2.metric("Questions Answered", f"{len(scored)}/{len(answers)}")
                tech_scores = [a["score"] for a in scored if a["type"] == "technical"]
                behav_scores = [a["score"] for a in scored if a["type"] == "behavioral"]
                c3.metric("Technical vs Behavioral avg",
                          f"{(statistics.mean(tech_scores) if tech_scores else 0):.1f} / {(statistics.mean(behav_scores) if behav_scores else 0):.1f}")

                if not st.session_state.get("session_persisted"):
                    try:
                        skill_pct = st.session_state.skill_analysis.match_percentage if st.session_state.skill_analysis else None
                        storage.save_session(
                            candidate_name=st.session_state.name,
                            job_role=st.session_state.matched_role,
                            experience_level=st.session_state.experience_level,
                            average_score=round(avg_score, 1),
                            answers=answers,
                            skill_match_pct=skill_pct,
                        )
                        st.session_state.session_persisted = True
                    except Exception:
                        pass  # persistence is best-effort; never block the UI on a storage error

                if st.button("📄 Generate Overall Performance Report", type="primary"):
                    qa_summary_lines = [
                        f"{i+1}. [{a['type']}] {a['question']} — Score: {a['score']}/10"
                        for i, a in enumerate(scored)
                    ]
                    prompt = build_final_report_prompt(
                        name=st.session_state.name,
                        job_role=st.session_state.matched_role,
                        experience_level=st.session_state.experience_level,
                        qa_summary="\n".join(qa_summary_lines),
                        average_score=round(avg_score, 1),
                    )
                    try:
                        with st.spinner("🤖 Generating your performance report via IBM watsonx.ai..."):
                            client = get_watsonx_client()
                            st.session_state.final_report_md = client.generate(prompt)
                    except WatsonxNotConfigured as e:
                        st.error(f"⚠️ watsonx.ai is not configured: {e}")
                    except Exception as e:
                        st.error(f"⚠️ Report generation failed: {e}")

                if st.session_state.final_report_md:
                    st.markdown(st.session_state.final_report_md)
                    st.download_button(
                        "⬇️ Download Performance Report",
                        data=st.session_state.final_report_md,
                        file_name=f"{st.session_state.name.replace(' ', '_')}_mock_interview_report.md",
                        mime="text/markdown",
                    )
            else:
                st.info("All questions were skipped — no scores to report.")

            with st.expander("📝 Full Q&A Transcript", expanded=False):
                for i, a in enumerate(answers, 1):
                    st.markdown(f"**Q{i}. [{a['type']}] {a['question']}**")
                    st.markdown(f"*Your answer:* {a['answer']}")
                    st.markdown(a["evaluation"])
                    st.divider()

            if st.button("🔄 Start New Mock Interview Session"):
                st.session_state.mock_questions = []
                st.session_state.mock_index = 0
                st.session_state.mock_answers = []
                st.session_state.mock_active = False
                st.session_state.mock_complete = False
                st.session_state.final_report_md = None
                st.session_state.session_persisted = False
                st.rerun()

# =======================================================================
# TAB 4 — Progress Dashboard
# =======================================================================
with tab_dashboard:
    if not st.session_state.mock_answers:
        st.markdown('<span class="itc-preview-tag">Preview · example data</span>', unsafe_allow_html=True)
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        pcol1.markdown(render_stat_card("📝", "Questions Attempted", "18", dim=True), unsafe_allow_html=True)
        pcol2.markdown(render_stat_card("🎯", "Average Score", "84%", dim=True), unsafe_allow_html=True)
        pcol3.markdown(render_stat_card("💪", "Strongest Area", "Technical", dim=True), unsafe_allow_html=True)
        pcol4.markdown(render_stat_card("📈", "Needs Improvement", "HR", dim=True), unsafe_allow_html=True)
        st.markdown('<div class="itc-section-gap"></div>', unsafe_allow_html=True)
        st.info("Complete a mock interview session in the **Mock Interview** tab to replace this preview with your real progress dashboard.")
    else:
        answers = st.session_state.mock_answers
        scored = [a for a in answers if a["evaluation"] != "_Skipped — not evaluated._"]

        st.markdown(f"#### Session Overview — {st.session_state.name} · {st.session_state.matched_role}")

        if scored:
            avg_score = statistics.mean(a["score"] for a in scored)
            rcol, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
            with rcol:
                st.markdown(f'<div class="itc-stat-card">{render_confidence_ring(avg_score, "Average Score")}</div>', unsafe_allow_html=True)
            best = max(scored, key=lambda a: a["score"])
            worst = min(scored, key=lambda a: a["score"])
            c2.markdown(render_stat_card("📝", "Questions Answered", str(len(scored))), unsafe_allow_html=True)
            c3.markdown(render_stat_card("💪", "Strongest Answer", f"{best['score']}/10"), unsafe_allow_html=True)
            c4.markdown(render_stat_card("📈", "Needs Most Work", f"{worst['score']}/10"), unsafe_allow_html=True)

            st.markdown("##### Score by Question")
            chart_data = {f"Q{i+1}": a["score"] for i, a in enumerate(scored)}
            st.bar_chart(chart_data)

            st.markdown("##### Score by Question Type")
            tech_scores = [a["score"] for a in scored if a["type"] == "technical"]
            behav_scores = [a["score"] for a in scored if a["type"] == "behavioral"]
            type_data = {}
            if tech_scores:
                type_data["Technical"] = round(statistics.mean(tech_scores), 1)
            if behav_scores:
                type_data["Behavioral"] = round(statistics.mean(behav_scores), 1)
            if type_data:
                st.bar_chart(type_data)

        if st.session_state.skill_analysis:
            sa = st.session_state.skill_analysis
            st.markdown("##### Resume Skill Coverage (from Setup tab)")
            st.progress(min(sa.match_percentage / 100, 1.0), text=f"{sa.match_percentage:.0f}% core skill coverage for {sa.role}")

        st.divider()
        st.markdown("##### 📈 Progress Over Time (all sessions for this name)")
        st.caption(
            "Every completed mock interview is saved to a local database, so this "
            "trend persists across app restarts and browser refreshes — not just "
            "within the current tab."
        )
        try:
            history = storage.get_history(st.session_state.name, limit=20)
        except Exception:
            history = []

        if len(history) <= 1:
            st.info("Complete more mock interview sessions to build a trend line here.")
        else:
            history_sorted = list(reversed(history))  # oldest -> newest for a left-to-right trend
            trend_data = {
                f"Session {i+1}": h["average_score"]
                for i, h in enumerate(history_sorted) if h["average_score"] is not None
            }
            st.line_chart(trend_data)
            with st.expander(f"📋 All {len(history)} saved sessions"):
                for h in history:
                    from datetime import datetime
                    when = datetime.fromtimestamp(h["created_at"]).strftime("%Y-%m-%d %H:%M")
                    st.markdown(
                        f"**{when}** · {h['job_role']} ({h['experience_level']}) — "
                        f"{h['average_score']}/10 avg over {h['questions_answered']} questions"
                        + (f" · {h['skill_match_pct']:.0f}% skill match" if h['skill_match_pct'] is not None else "")
                    )

st.markdown('<div class="itc-section-gap"></div>', unsafe_allow_html=True)
st.markdown("""
<div class="itc-footer">
    <div class="itc-footer-label">Powered by</div>
    <div class="itc-footer-pills">
        <span class="itc-footer-pill">☁️ IBM watsonx.ai</span>
        <span class="itc-footer-pill">🧠 Granite 4</span>
        <span class="itc-footer-pill">🔎 RAG Pipeline</span>
        <span class="itc-footer-pill">🎈 Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)
st.caption(
    "Local knowledge base covers Software Engineering, Data Science, Data Analysis, "
    "Product Management, HR, DevOps, Marketing, and Finance roles · session history persisted locally."
)
