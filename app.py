
"""
CareerMatch AI - Job Recommendation Platform
Upload a resume, extract skills, and get ranked job matches.
Powered by TF-IDF and cosine similarity.

Run:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
import re
import sys
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="CareerMatch AI | Job Recommendation System",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

try:
    _ver = tuple(int(x) for x in st.__version__.split(".")[:2])
except (ValueError, AttributeError):
    _ver = (0, 0)

STRETCH = (
    {"width": "stretch"}
    if _ver >= (1, 52)
    else {"use_container_width": True}
)

# =========================================================
# CONSTANTS
# =========================================================
ROLE_OPTIONS = [
    "Data Scientist",
    "Machine Learning Engineer",
    "Data Analyst",
    "Python Developer",
    "AI Engineer",
    "Software Engineer",
]

JOB_TYPE_OPTIONS = [
    "Any", "Full-time", "Part-time", "Internship", "Remote"
]

TOP_N_OPTIONS = [5, 10, 15, 20]

LOCATION_COLUMNS = [
    "job_location", "location", "city", "work_location"
]
TYPE_COLUMNS = ["work_type", "job_type"]
LEVEL_COLUMNS = ["level", "experience_level"]
COMPANY_COLUMNS = ["company", "company_name", "employer"]
LINK_COLUMNS = ["job_link", "job_url", "url", "link", "apply_link"]

MAX_PDF_MB = 200
MAX_PDF_PAGES = 15

INDIGO = "#4338CA"
TEAL = "#0F766E"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#475569"
# =========================================================
# COMPLETE LIGHT THEME / HIGH VISIBILITY CSS
# =========================================================
st.markdown(
    """
<style>
@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

/* MAIN PAGE */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: #F4F7FC !important;
    color: #111827 !important;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1350px;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* GLOBAL TEXT VISIBILITY */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] .stMarkdown {
    color: #172033;
}

[data-testid="stCaptionContainer"] p {
    color: #475569 !important;
    font-size: 13px !important;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #CBD5E1 !important;
}

[data-testid="stSidebar"] * {
    color: #172033;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #111827 !important;
    font-weight: 800 !important;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 5px 2px 18px;
}

.brand-logo {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
    background: linear-gradient(135deg,#4338CA,#0F766E);
    box-shadow: 0 5px 14px rgba(67,56,202,.25);
}

.brand-title {
    font-weight: 800;
    font-size: 17px;
    color: #111827 !important;
}

.brand-sub {
    font-size: 11px;
    color: #64748B !important;
    letter-spacing: .07em;
    text-transform: uppercase;
}

.side-card {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 13px;
    font-size: 13px;
    line-height: 1.8;
    color: #1E293B !important;
}

/* HERO BANNER */
.hero {
    background: linear-gradient(
        120deg,
        #312E81 0%,
        #4338CA 52%,
        #0F766E 100%
    );
    color: #FFFFFF !important;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(67,56,202,.20);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 31px;
    font-weight: 800;
    margin: 5px 0;
}

.hero p {
    color: #E0E7FF !important;
    font-size: 15px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,.17);
    border: 1px solid rgba(255,255,255,.4);
    color: #FFFFFF !important;
    padding: 5px 13px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
}

/* SECTION HEADINGS */
.sec {
    margin: 25px 0 12px;
}

.sec h3 {
    color: #111827 !important;
    font-size: 20px;
    font-weight: 800;
    margin: 0;
}

.sec p {
    color: #475569 !important;
    font-size: 13px;
    margin-top: 4px;
}

/* PROCESS STEPS */
.step {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 14px;
    padding: 17px;
    display: flex;
    gap: 12px;
    min-height: 85px;
    box-shadow: 0 2px 7px rgba(15,23,42,.04);
}

.step-n {
    min-width: 32px;
    height: 32px;
    border-radius: 9px;
    background: #E0E7FF;
    color: #3730A3 !important;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
}

.step b {
    color: #111827 !important;
    font-size: 14px;
}

.step span {
    display: block;
    color: #475569 !important;
    font-size: 12px;
    margin-top: 5px;
}

/* KPI CARDS */
.kpi {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 5px solid var(--accent,#4338CA);
    border-radius: 15px;
    padding: 17px;
    min-height: 115px;
    box-shadow: 0 3px 10px rgba(15,23,42,.05);
}

.kpi-label {
    font-size: 11px;
    font-weight: 700;
    color: #475569 !important;
    letter-spacing: .07em;
    text-transform: uppercase;
}

.kpi-value {
    font-size: 24px;
    font-weight: 800;
    color: #111827 !important;
    margin-top: 7px;
    overflow-wrap: anywhere;
}

.kpi-note {
    font-size: 12px;
    color: #475569 !important;
    margin-top: 5px;
}

/* JOB CARDS */
.job-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 16px;
    padding: 19px;
    margin-bottom: 15px;
    box-shadow: 0 3px 10px rgba(15,23,42,.05);
}

.job-card:hover {
    border-color: #818CF8;
    box-shadow: 0 8px 20px rgba(67,56,202,.10);
}

.job-head {
    display: flex;
    justify-content: space-between;
    gap: 15px;
}

.job-rank {
    font-size: 11px;
    font-weight: 800;
    color: #4338CA !important;
}

.job-title {
    font-size: 19px;
    font-weight: 800;
    color: #111827 !important;
    margin-top: 4px;
}

.job-meta {
    font-size: 13px;
    color: #475569 !important;
    margin-top: 5px;
}

.score {
    text-align: center;
    min-width: 85px;
    border-radius: 13px;
    padding: 9px;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
}

.score b {
    display: block;
    font-size: 22px;
    font-weight: 800;
    color: var(--c) !important;
}

.score small {
    font-size: 10px;
    color: #475569 !important;
    text-transform: uppercase;
}

.bar {
    height: 9px;
    border-radius: 20px;
    background: #E2E8F0;
    margin: 15px 0;
    overflow: hidden;
}

.bar span {
    display: block;
    height: 100%;
    border-radius: 20px;
}

.chip-label {
    font-size: 11px;
    font-weight: 800;
    color: #475569 !important;
    margin: 12px 0 6px;
    text-transform: uppercase;
}

.chip {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 600;
    margin: 3px;
}

.chip.have {
    background: #DCFCE7;
    color: #166534 !important;
    border: 1px solid #86EFAC;
}

.chip.miss {
    background: #FEF3C7;
    color: #92400E !important;
    border: 1px solid #FCD34D;
}

.chip.plain {
    background: #E0E7FF;
    color: #3730A3 !important;
    border: 1px solid #A5B4FC;
}

.apply {
    display: inline-block;
    margin-top: 10px;
    font-size: 13px;
    font-weight: 700;
    color: #4338CA !important;
    text-decoration: none;
}

/* INFORMATION BOXES */
.note {
    background: #EFF6FF;
    border: 1px solid #93C5FD;
    color: #1E3A8A !important;
    border-radius: 12px;
    padding: 13px;
    font-size: 13px;
    margin: 10px 0;
}

.warn {
    background: #FFFBEB;
    border: 1px solid #FCD34D;
    color: #92400E !important;
    border-radius: 12px;
    padding: 13px;
    font-size: 13px;
    margin: 10px 0;
}

/* INPUT FIELDS */
div[data-baseweb="input"],
div[data-baseweb="textarea"],
div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 9px !important;
}

input,
textarea,
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
    background: #FFFFFF !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    caret-color: #4338CA !important;
}

input::placeholder,
textarea::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

div[data-baseweb="select"] span {
    color: #111827 !important;
}

/* DROPDOWNS */
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
[role="listbox"],
[role="option"] {
    background: #FFFFFF !important;
    color: #111827 !important;
}

[role="option"]:hover {
    background: #E0E7FF !important;
    color: #312E81 !important;
}

/* BUTTONS */
.stButton > button,
.stDownloadButton > button {
    background: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 42px;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg,#3730A3,#0F766E) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 5px 14px rgba(67,56,202,.20);
}

.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

/* TABS */
button[data-baseweb="tab"] {
    font-weight: 700 !important;
}

button[data-baseweb="tab"] p {
    color: #334155 !important;
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #3730A3 !important;
}

/* ALERTS */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}

[data-testid="stAlert"] p {
    color: #14532D !important;
    font-weight: 600;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: 2px dashed #818CF8 !important;
    border-radius: 13px !important;
}

[data-testid="stFileUploader"] section * {
    color: #1E293B !important;
}

/* EXPANDERS AND TABLES */
[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
}

/* FOOTER */
.footer-note {
    text-align: center;
    color: #64748B !important;
    font-size: 12px;
    margin-top: 35px;
}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# SMALL HELPERS
# =========================================================
esc = html.escape


def section(title: str, caption: str = "") -> None:
    cap = f"<p>{esc(caption)}</p>" if caption else ""
    st.markdown(
        f'<div class="sec"><h3>{esc(title)}</h3>{cap}</div>',
        unsafe_allow_html=True,
    )


def kpi(column, label: str, value, note: str = "", accent: str = INDIGO) -> None:
    column.markdown(
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(str(value))}</div>'
        f'<div class="kpi-note">{esc(note)}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str, kind: str = "note") -> None:
    st.markdown(
        f'<div class="{kind}">{esc(text)}</div>',
        unsafe_allow_html=True,
    )


def as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        text = value.strip().strip("[]")
        return [
            p.strip().strip("'\"")
            for p in text.split(",")
            if p.strip().strip("'\"")
        ]
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return [str(value)]


def first_value(row, candidates: list[str], default: str = "") -> str:
    for column in candidates:
        if column in row.index:
            value = row[column]
            if pd.notna(value) and str(value).strip():
                return str(value).strip()
    return default


def find_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {c.lower().strip(): c for c in frame.columns}
    for name in candidates:
        if name in lookup:
            return lookup[name]
    return None


def score_band(score: float) -> tuple[str, str]:
    if score >= 70:
        return "Strong", GREEN
    if score >= 40:
        return "Good", TEAL
    if score >= 20:
        return "Fair", AMBER
    return "Low", SLATE


def chips(items: list[str], kind: str) -> str:
    return "".join(
        f'<span class="chip {kind}">{esc(i)}</span>'
        for i in items
    )


def safe_link(url: str) -> str:
    return (
        url
        if re.match(r"^https?://", url.strip(), re.IGNORECASE)
        else ""
    )


def dedupe(items) -> list[str]:
    seen, result = set(), []
    for item in items:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            result.append(text)
    return result


# =========================================================
# PLOTLY CHART STYLE
# =========================================================
def show(fig: go.Figure) -> None:
    st.plotly_chart(
        fig,
        config={"displaylogo": False, "responsive": True},
        **STRETCH,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=30, r=45, t=65, b=45),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Inter, Segoe UI, sans-serif",
            size=15,
            color="#111827",
        ),
        title_font=dict(size=21, color="#111827"),
        legend=dict(
            font=dict(size=14, color="#1E293B"),
            bgcolor="#FFFFFF",
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            font=dict(color="#FFFFFF", size=14),
        ),
    )

    fig.update_xaxes(
        gridcolor="#DCE3ED",
        zerolinecolor="#94A3B8",
        tickfont=dict(size=14, color="#1E293B"),
        title_font=dict(size=16, color="#111827"),
    )

    fig.update_yaxes(
        gridcolor="#DCE3ED",
        zerolinecolor="#94A3B8",
        tickfont=dict(size=14, color="#1E293B"),
        title_font=dict(size=16, color="#111827"),
    )

    fig.update_traces(
        textfont=dict(size=14, color="#111827")
    )

    return fig


# =========================================================
# MODEL + RESUME PROCESSING
# =========================================================
try:
    from models.job_recommender import load_job_data, recommend_jobs
    from utils.skill_extractor import extract_skills

except ModuleNotFoundError as import_error:
    st.error(
        f"Missing module: {import_error.name}. "
        "Keep app.py in the project root next to models/ and utils/. "
        "Install packages using: pip install -r requirements.txt"
    )
    st.stop()


@st.cache_resource(show_spinner=False)
def get_model():
    return load_job_data()


def extract_resume_text(uploaded_file) -> tuple[str, int]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is not installed. Run: pip install pypdf"
        ) from exc

    data = uploaded_file.getvalue()

    if len(data) > MAX_PDF_MB * 1024 * 1024:
        raise ValueError(
            f"PDF is larger than {MAX_PDF_MB} MB."
        )

    try:
        reader = PdfReader(BytesIO(data))

        if reader.is_encrypted:
            try:
                unlocked = bool(reader.decrypt(""))
            except Exception:
                unlocked = False

            if not unlocked:
                raise ValueError(
                    "This PDF is password protected. "
                    "Remove protection and upload again."
                )

        pages = reader.pages[:MAX_PDF_PAGES]
        parts = [
            page.extract_text() or ""
            for page in pages
        ]

    except PdfReadError as exc:
        raise ValueError(
            "The uploaded PDF could not be read. "
            "It may be corrupted."
        ) from exc

    text = re.sub(r"\s+", " ", " ".join(parts)).strip()

    return text, len(pages)


def normalise_recommendations(
    frame: pd.DataFrame,
    candidate_skills: list[str],
) -> pd.DataFrame:

    df = frame.copy().reset_index(drop=True)

    if "title" not in df.columns:
        raise ValueError(
            "The recommender output has no title column."
        )

    if "match_score" not in df.columns:
        raise ValueError(
            "The recommender output has no match_score column."
        )

    df["title"] = (
        df["title"]
        .fillna("Untitled role")
        .astype(str)
    )

    score = pd.to_numeric(
        df["match_score"].astype(str).str.rstrip("%"),
        errors="coerce",
    ).fillna(0.0)

    if len(score) and score.max() <= 1.0:
        score = score * 100

    df["match_score"] = score.clip(0, 100).round(1)

    if "detected_job_skills" not in df.columns:
        df["detected_job_skills"] = [[] for _ in range(len(df))]

    df["detected_job_skills"] = (
        df["detected_job_skills"].apply(as_list)
    )

    mine = {s.lower() for s in candidate_skills}

    if "missing_skills" in df.columns:
        df["missing_skills"] = (
            df["missing_skills"].apply(as_list)
        )
    else:
        df["missing_skills"] = df[
            "detected_job_skills"
        ].apply(
            lambda skills: [
                x for x in skills if x.lower() not in mine
            ]
        )

    df["matched_skills"] = df[
        "detected_job_skills"
    ].apply(
        lambda skills: [
            x for x in skills if x.lower() in mine
        ]
    )

    return df


def export_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()

    for column in [
        "missing_skills",
        "detected_job_skills",
        "matched_skills",
    ]:
        if column in out.columns:
            out[column] = out[column].apply(
                lambda items: ", ".join(as_list(items))
            )

    return out


def run_analysis(
    name: str,
    resume_text: str,
    preferences: dict,
    top_n: int,
    source: str,
    pages: int,
):

    jobs, vectorizer, job_vectors = get_model()

    skills = dedupe(extract_skills(resume_text) or [])

    if not skills:
        note(
            "No matching technical skills were detected. "
            "Please check the skills section of your resume.",
            "warn",
        )
        return None

    recommendations = recommend_jobs(
        candidate_skills=skills,
        jobs=jobs,
        vectorizer=vectorizer,
        job_vectors=job_vectors,
        top_n=top_n,
        preferences=preferences,
    )

    if recommendations is None or len(recommendations) == 0:
        note(
            "No jobs matched your preferences. "
            "Try another location, role or job type.",
            "warn",
        )
        return None

    return {
        "name": name.strip(),
        "skills": skills,
        "recommendations": normalise_recommendations(
            recommendations, skills
        ),
        "preferences": dict(preferences),
        "top_n": top_n,
        "source": source,
        "pages": pages,
        "words": len(resume_text.split()),
        "resume_text": resume_text,
        "created": datetime.now(),
    }


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown(
    '<div class="brand">'
    '<div class="brand-logo">💼</div>'
    '<div>'
    '<div class="brand-title">CareerMatch AI</div>'
    '<div class="brand-sub">Job Recommendation</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

st.sidebar.subheader("Personalise your search")

preferred_roles = st.sidebar.multiselect(
    "Preferred job roles",
    ROLE_OPTIONS,
    placeholder="Select job roles",
)

preferred_location = st.sidebar.text_input(
    "Preferred location",
    placeholder="Example: Pune",
)

preferred_job_type = st.sidebar.selectbox(
    "Preferred job type",
    JOB_TYPE_OPTIONS,
)

st.sidebar.subheader("Recommendation settings")

top_n = st.sidebar.selectbox(
    "Number of recommendations",
    TOP_N_OPTIONS,
    index=1,
)

preferences = {
    "job_titles": preferred_roles,
    "location": preferred_location.strip(),
    "job_type": (
        ""
        if preferred_job_type == "Any"
        else preferred_job_type
    ),
}

st.sidebar.divider()

with st.sidebar.expander("How it works"):
    st.markdown(
        """
        1. Your resume text is read in memory.
        2. Technical skills are extracted.
        3. Skills are compared with job descriptions.
        4. Jobs are ranked using TF-IDF and cosine similarity.
        5. Missing skills are highlighted.
        """
    )

st.sidebar.markdown(
    '<div class="side-card">'
    '🔒 <b>Privacy</b><br>'
    'Resumes are processed in memory and are not saved to disk.'
    '</div>',
    unsafe_allow_html=True,
)

# =========================================================
# HEADER
# =========================================================
st.markdown(
    '<div class="hero">'
    '<span class="hero-tag">AI-powered career matching</span>'
    '<h1>Find Jobs That Match Your Skills</h1>'
    '<p>Upload your resume and discover ranked job opportunities, '
    'matched skills, missing skills and a personalised learning roadmap.</p>'
    '</div>',
    unsafe_allow_html=True,
)

# =========================================================
# LOAD MODEL
# =========================================================
try:
    with st.spinner("Loading job dataset and ML model..."):
        jobs, vectorizer, job_vectors = get_model()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.caption(
        "Check that your job dataset and model files exist."
    )
    st.stop()

# =========================================================
# DASHBOARD KPIs
# =========================================================
m1, m2, m3, m4 = st.columns(4)

kpi(
    m1, "Job records",
    f"{len(jobs):,}",
    "Available in database",
    INDIGO,
)

try:
    feature_count = (
        f"{len(vectorizer.get_feature_names_out()):,}"
    )
except Exception:
    feature_count = "N/A"

kpi(
    m2, "TF-IDF features",
    feature_count,
    "Vocabulary size",
    TEAL,
)

kpi(
    m3, "Algorithm",
    "TF-IDF + Cosine",
    "Similarity ranking",
    "#7C3AED",
)

kpi(
    m4, "System status",
    "Ready",
    "Model loaded successfully",
    GREEN,
)

# =========================================================
# RESUME INPUT
# =========================================================
st.write("")

s1, s2, s3 = st.columns(3)

for col, number, title, description in [
    (s1, "1", "Add your resume", "Upload a PDF or paste text"),
    (s2, "2", "Analyze resume", "Extract skills and match jobs"),
    (s3, "3", "Review results", "Explore matches and skill gaps"),
]:
    col.markdown(
        f'<div class="step">'
        f'<div class="step-n">{number}</div>'
        f'<div><b>{title}</b>'
        f'<span>{description}</span></div></div>',
        unsafe_allow_html=True,
    )

section(
    "Your Resume",
    "Text-based PDFs work best. Scanned image PDFs may not be readable.",
)

left, right = st.columns([2, 1])

with left:

    candidate_name = st.text_input(
        "Candidate name",
        placeholder="Enter your name",
    )

    input_tab_pdf, input_tab_text = st.tabs(
        ["📄 Upload PDF", "📝 Paste resume text"]
    )

    with input_tab_pdf:
        uploaded_file = st.file_uploader(
            "Upload resume (PDF)",
            type=["pdf"],
            label_visibility="collapsed",
        )

    with input_tab_text:
        pasted_text = st.text_area(
            "Paste resume text",
            height=180,
            label_visibility="collapsed",
            placeholder="Paste the text of your resume here...",
        )

with right:
    st.markdown(
        '<div class="note">'
        '<b>Supported formats</b><br>'
        f'PDF up to {MAX_PDF_MB} MB<br>'
        f'First {MAX_PDF_PAGES} pages are processed.'
        '<br><br>'
        'Your resume is processed in memory and is not saved to disk.'
        '</div>',
        unsafe_allow_html=True,
    )

# =========================================================
# ANALYZE BUTTON
# =========================================================
if st.button(
    "🚀 Analyze Resume & Find Jobs",
    type="primary",
    **STRETCH,
):

    if not candidate_name.strip():
        st.warning("Please enter your name.")

    elif uploaded_file is None and not pasted_text.strip():
        st.warning(
            "Please upload your PDF resume or paste your resume text."
        )

    else:
        try:
            with st.spinner("Analyzing your resume..."):

                if uploaded_file is not None:
                    resume_text, page_count = extract_resume_text(
                        uploaded_file
                    )
                    source = f"PDF: {uploaded_file.name}"

                else:
                    resume_text = re.sub(
                        r"\s+", " ", pasted_text
                    ).strip()
                    page_count = 0
                    source = "Pasted text"

                if len(resume_text.split()) < 15:
                    note(
                        "Very little readable text was found. "
                        "Please upload a text-based PDF or paste more text.",
                        "warn",
                    )
                    analysis_result = None

                else:
                    analysis_result = run_analysis(
                        candidate_name,
                        resume_text,
                        preferences,
                        top_n,
                        source,
                        page_count,
                    )

            if analysis_result is not None:
                st.session_state["analysis"] = analysis_result
                st.success(
                    "Your resume has been analyzed successfully!"
                )

        except ValueError as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"Resume analysis failed: {error}")


# =========================================================
# REPORT BUILDER
# =========================================================
def build_report(
    result: dict,
    gap_table: pd.DataFrame,
) -> str:

    recs = result["recommendations"]

    lines = [
        f"# Career Match Report - {result['name']}",
        f"_Generated {result['created']:%d %b %Y, %H:%M}_",
        "",
        "## Detected skills",
        ", ".join(result["skills"]),
        "",
        "## Top job recommendations",
    ]

    for rank, (_, job) in enumerate(
        recs.iterrows(), start=1
    ):

        place = first_value(
            job,
            LOCATION_COLUMNS,
            "Location not specified",
        )

        lines.append(
            f"{rank}. **{job['title']}** - "
            f"{job['match_score']:.1f}% match ({place})"
        )

        if job["missing_skills"]:
            lines.append(
                "   - Skills to develop: "
                + ", ".join(job["missing_skills"])
            )

    lines += ["", "## Skill gap priorities"]

    if gap_table.empty:
        lines.append(
            "No additional skills detected in recommended jobs."
        )

    else:
        for _, row in gap_table.head(10).iterrows():
            lines.append(
                f"- {row['Skill']} - in {row['Jobs']} of "
                f"{len(recs)} jobs ({row['Priority']} priority)"
            )

    lines += [
        "",
        "_Similarity scores measure textual similarity, "
        "not hiring probability._",
    ]

    return "\n".join(lines)


# =========================================================
# RESULTS
# =========================================================
analysis = st.session_state.get("analysis")

if analysis:

    recs: pd.DataFrame = analysis["recommendations"]
    skills: list[str] = analysis["skills"]

    missing_counter = Counter(
        skill
        for items in recs["missing_skills"]
        for skill in items
    )

    matched_counter = Counter(
        skill
        for items in recs["matched_skills"]
        for skill in items
    )

    gap_rows = []

    for skill, count in missing_counter.most_common():

        share = count / len(recs)

        gap_rows.append({
            "Skill": skill,
            "Jobs": count,
            "Share of jobs %": round(share * 100, 1),
            "Priority": (
                "High" if share >= 0.5
                else "Medium" if share >= 0.25
                else "Low"
            ),
        })

    gap_table = pd.DataFrame(
        gap_rows,
        columns=[
            "Skill",
            "Jobs",
            "Share of jobs %",
            "Priority",
        ],
    )

    # CLEAR RESULTS
    with st.sidebar:
        if st.button(
            "🗑️ Clear Results",
            key="clear_results",
            **STRETCH,
        ):
            del st.session_state["analysis"]
            st.rerun()

    st.divider()

    st.markdown(
        f"## Welcome, {esc(analysis['name'])}! 👋"
    )

    st.caption(
        f"{analysis['source']} • "
        f"Analyzed {analysis['created']:%d %b %Y, %H:%M}"
    )

    if (
        analysis["preferences"] != preferences
        or analysis["top_n"] != top_n
    ):
        note(
            "Your sidebar preferences have changed. "
            "Analyze your resume again to refresh the results."
        )

    best = float(recs["match_score"].max())
    avg = float(recs["match_score"].mean())

    k1, k2, k3, k4, k5 = st.columns(5)

    kpi(
        k1, "Skills detected",
        len(skills), "From your resume", INDIGO
    )

    kpi(
        k2, "Jobs recommended",
        len(recs), f"Top {analysis['top_n']} requested", TEAL
    )

    kpi(
        k3, "Best match",
        f"{best:.1f}%", score_band(best)[0], score_band(best)[1]
    )

    kpi(
        k4, "Average match",
        f"{avg:.1f}%", "Across recommendations", "#7C3AED"
    )

    kpi(
        k5, "Skill gaps",
        len(missing_counter), "Unique skills to develop", AMBER
    )

    tab_overview, tab_jobs, tab_gap, tab_report = st.tabs(
        [
            "📊 Overview",
            "💼 Job Recommendations",
            "🎯 Skill Gap Analysis",
            "📝 Report & Export",
        ]
    )

    # =====================================================
    # OVERVIEW TAB
    # =====================================================
    with tab_overview:

        section(
            "Your Detected Skills",
            f"{len(skills)} technical skills found in your resume",
        )

        st.markdown(
            chips(skills, "plain"),
            unsafe_allow_html=True,
        )

        left, right = st.columns([1.5, 1])

        with left:

            section(
                "Match Score by Job",
                "Higher scores indicate greater textual similarity.",
            )

            ordered = recs.sort_values(
                "match_score",
                ascending=True,
            )

            labels = [
                f"{i}. {title[:42]}{'…' if len(title) > 42 else ''}"
                for i, title in zip(
                    ordered.index + 1,
                    ordered["title"],
                )
            ]

            fig = go.Figure(
                go.Bar(
                    x=ordered["match_score"],
                    y=labels,
                    orientation="h",
                    marker_color=[
                        score_band(s)[1]
                        for s in ordered["match_score"]
                    ],
                    text=[
                        f"{s:.1f}%"
                        for s in ordered["match_score"]
                    ],
                    textposition="outside",
                    hovertemplate=(
                        "%{y}<br>%{x:.1f}%<extra></extra>"
                    ),
                )
            )

            style_fig(
                fig,
                max(320, 34 * len(recs) + 60),
            )

            fig.update_xaxes(
                range=[0, max(100, best * 1.15)],
                title_text="Match Score (%)",
            )

            show(fig)

        with right:

            section(
                "Match Quality",
                "Number of jobs in each match category",
            )

            bands = Counter(
                score_band(s)[0]
                for s in recs["match_score"]
            )

            band_order = [
                "Strong", "Good", "Fair", "Low"
            ]

            colours = {
                "Strong": GREEN,
                "Good": TEAL,
                "Fair": AMBER,
                "Low": SLATE,
            }

            donut = go.Figure(
                go.Pie(
                    labels=[
                        b for b in band_order if bands.get(b)
                    ],
                    values=[
                        bands[b] for b in band_order if bands.get(b)
                    ],
                    hole=0.60,
                    marker=dict(
                        colors=[
                            colours[b]
                            for b in band_order if bands.get(b)
                        ]
                    ),
                    sort=False,
                    textinfo="label+percent",
                    textfont=dict(size=13, color="#111827"),
                )
            )

            style_fig(donut, 350)
            show(donut)

        type_col = find_column(recs, TYPE_COLUMNS)

        if type_col:

            section("Recommended Roles by Job Type")

            counts = (
                recs[type_col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
            )

            bar = go.Figure(
                go.Bar(
                    x=counts.index,
                    y=counts.values,
                    marker_color=INDIGO,
                    text=counts.values,
                    textposition="outside",
                )
            )

            style_fig(bar, 300)
            bar.update_yaxes(
                title_text="Number of Jobs",
                dtick=1,
            )

            show(bar)

        note(
            "Similarity scores measure textual similarity between "
            "your resume and job descriptions, not your chance of being hired."
        )

    # =====================================================
    # JOB RECOMMENDATIONS TAB
    # =====================================================
    with tab_jobs:

        section(
            "Recommended Job Opportunities",
            "Search, filter and explore your best-matching opportunities.",
        )

        f1, f2, f3, f4 = st.columns([2, 1.4, 1.4, 1.4])

        keyword = f1.text_input(
            "Search job title",
            placeholder="Example: Data Scientist",
        )

        location_col = find_column(
            recs, LOCATION_COLUMNS
        )

        type_col = find_column(
            recs, TYPE_COLUMNS
        )

        location_choice = "All locations"
        type_choice = "All types"

        if location_col:

            locations = sorted(
                recs[location_col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            location_choice = f2.selectbox(
                "Location",
                ["All locations"] + locations,
            )

        if type_col:

            types = sorted(
                recs[type_col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            type_choice = f3.selectbox(
                "Job type",
                ["All types"] + types,
            )

        sort_choice = f4.selectbox(
            "Sort by",
            [
                "Best match",
                "Fewest missing skills",
                "Title (A–Z)",
            ],
        )

        min_score = st.slider(
            "Minimum Match Score (%)",
            0, 100, 0,
        )

        view = recs.copy()

        if keyword.strip():
            view = view[
                view["title"].str.contains(
                    keyword.strip(),
                    case=False,
                    na=False,
                    regex=False,
                )
            ]

        if (
            location_col
            and location_choice != "All locations"
        ):
            view = view[
                view[location_col].astype(str)
                == location_choice
            ]

        if type_col and type_choice != "All types":
            view = view[
                view[type_col].astype(str)
                == type_choice
            ]

        view = view[
            view["match_score"] >= min_score
        ]

        if sort_choice == "Fewest missing skills":

            view = (
                view.assign(
                    _m=view["missing_skills"].apply(len)
                )
                .sort_values(
                    ["_m", "match_score"],
                    ascending=[True, False],
                )
                .drop(columns="_m")
            )

        elif sort_choice == "Title (A–Z)":
            view = view.sort_values("title")

        else:
            view = view.sort_values(
                "match_score",
                ascending=False,
            )

        st.caption(
            f"Showing {len(view)} of {len(recs)} recommendations"
        )

        if view.empty:
            note(
                "No jobs match your filters. "
                "Try clearing the search or lowering the minimum score.",
                "warn",
            )

        for rank, (_, job) in enumerate(
            view.iterrows(), start=1
        ):

            label, colour = score_band(
                job["match_score"]
            )

            meta = [
                first_value(job, COMPANY_COLUMNS),
                first_value(
                    job,
                    LOCATION_COLUMNS,
                    "Location not specified",
                ),
                first_value(job, TYPE_COLUMNS),
                first_value(job, LEVEL_COLUMNS),
            ]

            meta_html = " • ".join(
                esc(m) for m in meta if m
            )

            link = safe_link(
                first_value(job, LINK_COLUMNS)
            )

            apply_html = (
                f'<a class="apply" href="{esc(link, quote=True)}" '
                'target="_blank" rel="noopener noreferrer">'
                'View Job Posting →</a>'
                if link else ""
            )

            matched_html = (
                f'<div class="chip-label">Matched Skills</div>'
                f'{chips(job["matched_skills"], "have")}'
                if job["matched_skills"] else ""
            )

            missing_html = (
                f'<div class="chip-label">Skills to Develop</div>'
                f'{chips(job["missing_skills"], "miss")}'
                if job["missing_skills"]
                else
                '<div class="chip-label">Skills to Develop</div>'
                '<span class="chip have">None detected</span>'
            )

            st.markdown(
                f'<div class="job-card">'
                f'<div class="job-head">'
                f'<div>'
                f'<div class="job-rank">JOB #{rank}</div>'
                f'<div class="job-title">{esc(job["title"])}</div>'
                f'<div class="job-meta">{meta_html}</div>'
                f'</div>'
                f'<div class="score" style="--c:{colour}">'
                f'<b>{job["match_score"]:.0f}%</b>'
                f'<small>{label} match</small>'
                f'</div>'
                f'</div>'
                f'<div class="bar"><span style="width:'
                f'{min(100.0, job["match_score"]):.1f}%;'
                f'background:{colour}"></span></div>'
                f'{matched_html}'
                f'{missing_html}'
                f'{apply_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        if not view.empty:

            st.download_button(
                "⬇️ Download Recommendations (CSV)",
                export_frame(view).to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="job_recommendations.csv",
                mime="text/csv",
                key="dl_recs",
            )

    # =====================================================
    # SKILL GAP ANALYSIS TAB
    # =====================================================
    with tab_gap:

        section(
            "Skill Gap Analysis",
            "Understand which skills you already have and which skills you can develop.",
        )

        g1, g2 = st.columns(2)

        with g1:

            st.markdown("**✅ Strengths in Demand**")

            if matched_counter:

                st.markdown(
                    chips(
                        [
                            f"{s} ({c})"
                            for s, c in matched_counter.most_common(15)
                        ],
                        "have",
                    ),
                    unsafe_allow_html=True,
                )

            else:
                st.caption(
                    "No overlap detected between your skills and recommended jobs."
                )

        with g2:

            st.markdown("**📌 Skills Worth Developing**")

            if missing_counter:

                st.markdown(
                    chips(
                        [
                            f"{s} ({c})"
                            for s, c in missing_counter.most_common(15)
                        ],
                        "miss",
                    ),
                    unsafe_allow_html=True,
                )

            else:
                st.success(
                    "No additional skills detected in current recommendations."
                )

        if not gap_table.empty:

            section(
                "Learning Priorities",
                "Skills that appear in the most recommended jobs.",
            )

            top_gaps = (
                gap_table.head(12)
                .iloc[::-1]
            )

            priority_colours = {
                "High": RED,
                "Medium": AMBER,
                "Low": SLATE,
            }

            fig = go.Figure(
                go.Bar(
                    x=top_gaps["Jobs"],
                    y=top_gaps["Skill"],
                    orientation="h",
                    marker_color=[
                        priority_colours[p]
                        for p in top_gaps["Priority"]
                    ],
                    text=top_gaps["Jobs"],
                    textposition="outside",
                    hovertemplate=(
                        "%{y}: in %{x} jobs<extra></extra>"
                    ),
                )
            )

            style_fig(
                fig,
                max(300, 32 * len(top_gaps) + 70),
            )

            fig.update_xaxes(
                title_text=f"Number of Jobs (out of {len(recs)})",
                dtick=1,
            )

            show(fig)

            st.dataframe(
                gap_table,
                hide_index=True,
                **STRETCH,
                column_config={
                    "Share of jobs %": st.column_config.ProgressColumn(
                        "Share of jobs %",
                        min_value=0,
                        max_value=100,
                        format="%.0f%%",
                    )
                },
            )

            st.download_button(
                "⬇️ Download Skill Gap Table (CSV)",
                gap_table.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="skill_gap_analysis.csv",
                mime="text/csv",
                key="dl_gap",
            )

        note(
            "Skill gaps are based on skills detected in the recommended job descriptions. "
            "They are suggestions, not confirmed employer requirements."
        )

    # =====================================================
    # REPORT & EXPORT TAB
    # =====================================================
    with tab_report:

        section(
            "Career Report",
            "Download and review a summary of your job recommendations.",
        )

        report = build_report(
            analysis,
            gap_table,
        )

        r1, r2 = st.columns(2)

        r1.download_button(
            "⬇️ Download Report (Markdown)",
            report.encode("utf-8"),
            file_name="career_match_report.md",
            mime="text/markdown",
            key="dl_report",
            **STRETCH,
        )

        r2.download_button(
            "⬇️ Download All Results (CSV)",
            export_frame(recs).to_csv(
                index=False
            ).encode("utf-8"),
            file_name="job_recommendations_all.csv",
            mime="text/csv",
            key="dl_all",
            **STRETCH,
        )

        with st.expander(
            "Preview Career Report",
            expanded=True,
        ):
            st.markdown(report)

        with st.expander("Resume Details"):

            d1, d2, d3 = st.columns(3)

            kpi(
                d1, "Words Read",
                f"{analysis['words']:,}",
                "From your resume",
                INDIGO,
            )

            kpi(
                d2, "PDF Pages",
                analysis["pages"] or "-",
                "Pasted text has no pages",
                TEAL,
            )

            kpi(
                d3, "Skills Found",
                len(skills),
                "Unique skills",
                AMBER,
            )

            st.text_area(
                "Extracted Text (First 3,000 Characters)",
                analysis["resume_text"][:3000],
                height=160,
                disabled=True,
            )

# =========================================================
# FOOTER
# =========================================================
st.markdown(
    '<div class="footer-note">'
    'CareerMatch AI | Built with Python, Pandas, '
    'Scikit-learn, Plotly and Streamlit'
    '</div>',
    unsafe_allow_html=True,
)
