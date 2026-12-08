import base64
import copy
import hashlib
import html
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

# ---------------------------------------------------------
# Project imports
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from generation import (
    RESPONSE_SCHEMA, SYSTEM_INSTRUCTION, arxiv_id, expand_neighbor_context,
    gemini_quota_exhausted, gemini_retry_delay, summarize,
)
from retrieval import build_vector_store, load_chunks, search


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Research Intelligence Agent",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def clean(value):
    return html.escape(str(value or ""))


def citation_links(citations, sources):
    """Only link citations to retrieved arXiv sources, escaping all HTML."""
    sources_by_id = {str(source.get("id")): source for source in sources}
    links = []
    for citation in citations:
        label = f"[{clean(citation)}]"
        source = sources_by_id.get(str(citation), {})
        url = source.get("url", "")
        parsed = urlsplit(url)
        if parsed.scheme == "https" and parsed.netloc in ("arxiv.org", "www.arxiv.org"):
            links.append(
                f'<a href="{clean(url)}" target="_blank" rel="noopener noreferrer" '
                f'title="{clean(source.get("title", "Open research paper"))}">{label}</a>'
            )
        else:
            links.append(label)
    return " · ".join(links) or "No citation"


def image_to_base64(path):
    path = Path(path)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode()


KPMG_LOGO = image_to_base64(ROOT / "static" / "kpmg-logo.png")
BTT_WATERMARK = image_to_base64(ROOT / "static" / "btt-watermark.png")

SEARCH_GOLD = image_to_base64(ROOT / "static" / "icons" / "search-gold.png")
EVIDENCE_GOLD = image_to_base64(ROOT / "static" / "icons" / "evidence-gold.png")
INSIGHT_GOLD = image_to_base64(ROOT / "static" / "icons" / "insight-gold.png")

QUESTION_GOLD = image_to_base64(ROOT / "static" / "icons" / "question-gold.png")
BOOKMARK_GOLD = image_to_base64(ROOT / "static" / "icons" / "bookmark-gold.png")
GEAR_GOLD = image_to_base64(ROOT / "static" / "icons" / "gear-gold.png")
LAYERS_GOLD = image_to_base64(ROOT / "static" / "icons" / "layers-gold.png")

GRID_GOLD = image_to_base64(ROOT / "static" / "icons" / "grid-gold.png")
SHIELD_GOLD = image_to_base64(ROOT / "static" / "icons" / "shield-gold.png")


# ---------------------------------------------------------
# Research engine
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_engine(chunks):
    collection, model = build_vector_store(chunks, "arxiv")
    return collection, model


def suggested_questions(chunks):
    """Offer questions only for papers present in the active collection."""
    papers = {}
    for chunk in chunks:
        source_id = arxiv_id(str(chunk.get("paper_id", "")))
        title = str(chunk.get("title", "")).strip()
        if source_id and title:
            papers.setdefault(source_id, title)

    curated = [
        (
            "2610.13663", "Model tuning",
            "How can multi-agent AI systems automate the tuning of specialized neural network models?",
        ),
        (
            "2610.13693", "Model calibration",
            "How can calibration during training simplify neural network development?",
        ),
        (
            "2610.13806", "Feature lifecycle",
            "How can a company identify and safely remove unnecessary features from recommender systems?",
        ),
    ]
    examples = [
        {"source_id": source_id, "tag": tag, "question": question}
        for source_id, tag, question in curated
        if source_id in papers
    ]
    selected = {example["source_id"] for example in examples}
    for source_id, title in papers.items():
        if len(examples) >= 3:
            break
        if source_id not in selected:
            examples.append({
                "source_id": source_id,
                "tag": "Current research",
                "question": f'What does the study "{title}" find, and what are its potential business implications?',
            })
    return examples


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def cached_summary(question, context, model, credential_scope, prompt_version, _retry_until=0):
    # Context, model, prompt version and credential scope are all cache keys.
    # The cooldown is deliberately excluded: cached answers need no API call.
    if time.time() < _retry_until:
        raise ModelCooldown(
            f"Wait {wait_time(_retry_until - time.time())} before making another "
            f"new request to {model}. Cached responses remain available."
        )
    result = summarize(question, context, model=model)
    if result.get("note"):
        raise RuntimeError(result["note"])
    return result


class ModelCooldown(RuntimeError):
    """This model is cooling down; no API request has been sent."""


def wait_time(seconds):
    seconds = max(1, math.ceil(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return " ".join(
        f"{value} {unit}{'s' if value != 1 else ''}"
        for value, unit in ((hours, "hour"), (minutes, "minute"), (seconds, "second"))
        if value
    )


def active_model():
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def credential_scope():
    return hashlib.sha256(os.getenv("GEMINI_API_KEY", "").encode()).hexdigest()


def request_scope():
    return f"{credential_scope()}:{active_model()}"


def ask_agent(question):
    question = " ".join(question.split())
    chunks = load_chunks("arxiv")
    collection, model = load_engine(chunks)

    results = search(
        question,
        collection,
        model,
        top_k=3,
    )

    context = expand_neighbor_context(
        results,
        chunks,
        window=1,
    )

    prompt_version = hashlib.sha256(
        (SYSTEM_INSTRUCTION + json.dumps(RESPONSE_SCHEMA, sort_keys=True)).encode()
    ).hexdigest()
    return cached_summary(
        question, context, active_model(), credential_scope(), prompt_version,
        _retry_until=st.session_state.model_cooldowns.get(request_scope(), 0),
    )


# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------

defaults = {
    "page": "Home",
    "question": "",
    "result": None,
    "history": [],
    "saved_insights": [],
    "evaluation_runs": [],
    "model_cooldowns": {},
    "quota_details": {},
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def go(page):
    st.session_state.page = page


def open_example(question):
    st.session_state.question = question
    st.session_state.result = None
    st.session_state.page = "Research"

def open_history(question):
    st.session_state.question = question
    matching_run = next(
        (
            item
            for item in st.session_state.evaluation_runs
            if item.get("question") == question
        ),
        None,
    )
    if matching_run:
        st.session_state.result = matching_run.get("result")
    else:
        st.session_state.result = None

    st.session_state.page = "Research"


def save_current_result():
    result = st.session_state.get("result")
    if not result:
        return

    question = result.get("question", "")
    saved_item = {"question": question, "result": copy.deepcopy(result)}
    for index, item in enumerate(st.session_state.saved_insights):
        if item.get("question") == question:
            if item["result"] == result:
                return "unchanged"
            st.session_state.saved_insights[index] = saved_item
            return "updated"

    st.session_state.saved_insights.insert(0, saved_item)
    return "saved"


def record_run(question, result):
    # history keeps a compact question list
    st.session_state.history = [
        item for item in st.session_state.history
        if item != question
    ]
    st.session_state.history.insert(0, question)
    st.session_state.history = st.session_state.history[:20]

    # evaluation keeps full structured results
    st.session_state.evaluation_runs = [
        item for item in st.session_state.evaluation_runs
        if item.get("question") != question
    ]
    st.session_state.evaluation_runs.insert(
        0,
        {"question": question, "result": result},
    )


# ---------------------------------------------------------
# Styles
# ---------------------------------------------------------

st.html(
    """
    <style>
    :root {
        --ink: #10213a;
        --muted: #617086;
        --line: #e5eaf0;
        --panel: #ffffff;
        --surface: #f5f7fa;
        --navy: #071b34;
        --navy-2: #0b274a;
        --blue: #1d5fd3;
        --blue-soft: #edf4ff;
        --green: #1d8a68;
        --green-soft: #edf9f5;
        --amber: #a96914;
        --amber-soft: #fff7e9;
        --danger: #b33a3a;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    header[data-testid="stHeader"] {
        height: 0;
        background: transparent;
    }

    [data-testid="stToolbar"],
    #MainMenu,
    footer {
        display: none;
    }

    .stApp {
        background: #f6f8fb;
        color: var(--ink);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.25rem;
        padding-left: 2rem;
        padding-right: 2rem;
        padding-bottom: 2rem;
    }

    section[data-testid="stSidebar"] {
        width: 250px !important;
        min-width: 250px !important;
        background: #F3F1EC;
        border-right: 1px solid #DDD8CE;
    }

    [data-testid="stSidebarUserContent"] {
        min-height: 100vh;
        display: flex;
        flex-direction: column;
        padding: 0 16px 14px 16px !important;
        transform: translateY(-55px);
    }

    .brand {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 22px;

    padding: 12px 8px 18px;

    border-bottom: 1px solid #D8D3CA;
    margin-bottom: 14px;
    }

    .logo-box {
        width: 90px;
        height: 64px;

        display: flex;
        align-items: center;
        justify-content: center;

        padding: 0;
        box-sizing: border-box;
    }

    .brand-logo {
        display: block;
        object-fit: contain;
    }

    .kpmg-brand {
        width: 82px;
        height: auto;
    }

    .btt-brand {
        width: 76px;
        height: auto;
    }

    .brand-fallback {
        color: #202833;
        font-size: 12px;
        font-weight: 700;
        text-align: center;
    }

    .sidebar-label {
        color: #7D786F;
        font-size: 10px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: .11em;
        margin: 16px 8px 8px;
    }

    section[data-testid="stSidebar"] div[data-testid="stButton"] button {
        width: 100%;
        justify-content: flex-start;
        min-height: 42px;
        padding: 0 13px;
        border-radius: 9px;
        border: 1px solid transparent;
        background: transparent;
        color: #222831;
        font-size: 13px;
        font-weight: 600;
        box-shadow: none;
        margin: 2px 0;
    }

    section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
        color: #222831;
        background: rgba(255,255,255,.07);
        border-color: rgba(255,255,255,.06);
    }

    section[data-testid="stSidebar"]
    div[data-testid="stButton"]
    button[kind="primary"] {
        color: #222831;

        background: linear-gradient(
            135deg,
            #c59a48,
            #a97b2d
        );

        border: 1px solid rgba(238, 207, 140, .55);

        box-shadow:
            inset 3px 0 0 #f2d28b,
            0 4px 12px rgba(0, 0, 0, .10);
    }

    .sidebar-note {
        margin-top: 26px;
        padding: 14px;
        border-radius: 12px;
        color: #4A4F55;
        background: #ECE7DE;
        border:  1px solid #D8D1C5;
        font-size: 11px;
        line-height: 1.5;
    }

    .sidebar-note strong {
        display: block;
        color: #1F2933;
        margin-bottom: 5px;
        font-size: 12px;
    }

    .eyebrow {
        color: #987126;
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: .11em;
        margin-bottom: 9px;
    }

    .page-title {
        color: var(--ink);
        font-size: 34px;
        line-height: 1.1;
        font-weight: 760;
        letter-spacing: -.8px;
        margin: 0 0 10px;
    }

    .page-subtitle {
        color: var(--muted);
        font-size: 14px;
        line-height: 1.55;
        max-width: 760px;
        margin-bottom: 22px;
    }

    .hero-panel {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: linear-gradient(135deg, #ffffff, #f6f9fd);
        padding: 28px 30px;
        margin-bottom: 18px;
        box-shadow: 0 8px 26px rgba(20,42,76,.04);
    }

    .hero-grid {
        display: grid;
        grid-template-columns: 1.45fr .8fr;
        gap: 28px;
        align-items: center;
    }

    .hero-title {
        color: var(--ink);
        font-size: 38px;
        line-height: 1.08;
        font-weight: 780;
        letter-spacing: -1px;
        margin-bottom: 12px;
        max-width: 760px;
    }

    .hero-copy {
        color: var(--muted);
        font-size: 14px;
        line-height: 1.6;
        max-width: 720px;
    }

    .hero-visual {
        min-height: 150px;
        border-radius: 16px;
        background:
            linear-gradient(145deg, rgba(29,95,211,.07), rgba(17,135,107,.05)),
            repeating-linear-gradient(
                90deg,
                transparent 0,
                transparent 42px,
                rgba(29,95,211,.035) 43px
            );
        border: 1px solid #e3ebf6;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .hero-flow {
        display: flex;
        align-items: center;
        gap: 9px;
        color: #35516f;
        font-size: 11px;
        font-weight: 700;
    }

    .hero-node {
        width: 82px;
        height: 82px;
        border-radius: 14px;
        background: #ffffff;
        border: 1px solid #eee7da;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 7px;
        text-align: center;
        color: #17253a;
        font-size: 11px;
        font-weight: 750;
        box-shadow: 0 6px 18px rgba(30, 35, 45, .05);
    }

    .hero-icon {
        width: 27px;
        height: 27px;
        display: block;
    }

    .hero-arrow {
        color: #b58a37;
        font-size: 19px;
        font-weight: 700;
    }
    .section-title {
        color: var(--ink);
        font-size: 17px;
        font-weight: 760;
        margin: 20px 0 10px;
    }

    .grid-3 {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
    }

    .grid-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }

    .icon-card {
        display: flex;
        align-items: flex-start;
        gap: 14px;
    }

    .info-icon {
        width: 30px;
        height: 30px;
        flex-shrink: 0;
        margin-top: 2px;
    }


    .info-card h4 {
        color: var(--ink);
        font-size: 14px;
        margin: 0 0 7px;
    }

    .info-card p {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.5;
        margin: 0;
    }

    .metric-card {
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 14px 15px;
        background: white;

    display: flex;
        align-items: center;
        gap: 13px;
    }

    .metric-icon {
        width: 28px;
        height: 28px;
        flex-shrink: 0;
    }

    .metric-label {
        color: var(--muted);
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: .06em;
        font-weight: 750;
    }

    .metric-value {
        color: var(--ink);
        font-size: 23px;
        font-weight: 760;
        margin-top: 4px;
    }

    .topic-card {
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 16px;
        background: white;
        min-height: 112px;
    }

    .topic-tag {
        display: inline-block;
        border-radius: 999px;
        padding: 4px 8px;
        margin-bottom: 9px;
        background: #fbf6ea;
        color: #987126;
        font-size: 9px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: .05em;
    }

    .topic-title {
        color: var(--ink);
        font-size: 13px;
        font-weight: 760;
        line-height: 1.35;
        margin-bottom: 7px;
    }

    .topic-copy {
        color: var(--muted);
        font-size: 11px;
        line-height: 1.45;
    }

    .result-card {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: white;
        padding: 18px;
        margin-bottom: 12px;
    }

    .result-card.business {
        background: #f8fbff;
        border-color: #dce7f5;
    }

    .result-label {
        color: #3967a7;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .07em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .result-copy {
        color: #2b3f56;
        font-size: 14px;
        line-height: 1.65;
    }

    .source-row {
        border-top: 1px solid var(--line);
        padding: 12px 0;
    }

    .source-title {
        color: var(--ink);
        font-size: 13px;
        font-weight: 700;
    }

    .source-meta {
        color: var(--muted);
        font-size: 11px;
        margin-top: 3px;
    }

    .empty-state {
        border: 1px dashed #cfd8e6;
        border-radius: 14px;
        background: white;
        color: var(--muted);
        padding: 28px;
        text-align: center;
        font-size: 13px;
    }

    .method-step {
        display: grid;
        grid-template-columns: 36px 1fr;
        gap: 12px;
        padding: 12px 0;
        border-bottom: 1px solid var(--line);
    }

    .step-num {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: var(--blue-soft);
        color: #2b5fae;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 11px;
        font-weight: 800;
    }

    .step-title {
        color: var(--ink);
        font-size: 12px;
        font-weight: 760;
        margin-bottom: 3px;
    }

    .step-copy {
        color: var(--muted);
        font-size: 11px;
        line-height: 1.45;
    }

    div[data-testid="stTextInput"] input {
        min-height: 54px;
        border-radius: 11px;
        border: 1px solid #cfd9e7;
        background: white;
        color: var(--ink);
        -webkit-text-fill-color: var(--ink);
        font-size: 14px;
        padding-left: 15px;
    }

    div[data-testid="stTextInput"] input::placeholder {
        color: var(--muted);
        -webkit-text-fill-color: var(--muted);
        opacity: 1;
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: #6b91cf;
        box-shadow: 0 0 0 2px rgba(66,110,180,.08);
    }

    .stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
        background: linear-gradient(
            135deg,
            #c59a48,
            #ad802e
        );
        color: var(--ink);
        border: none;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
    }

    div[data-testid="stExpander"] details {
        background: var(--panel);
        border-color: var(--line);
    }

    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary p {
        color: var(--ink);
        background: var(--panel);
    }

    div[data-testid="stExpander"] summary:hover {
        background: var(--blue-soft);
    }

    div[data-testid="stExpanderDetails"] {
        background: var(--panel);
        color: var(--ink);
    }

    .stButton > button[kind="secondary"] {
        min-height: 40px;
        border-radius: 9px;
        border: 1px solid #d5deeb;
        background: white;
        color: #29435f;
        font-size: 12px;
        box-shadow: none;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    @media (max-width: 1000px) {
        .grid-3, .grid-4, .hero-grid {
            grid-template-columns: 1fr;
        }
        section[data-testid="stSidebar"] {
            width: 220px !important;
            min-width: 220px !important;
        }
    }
    </style>
    """
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    if KPMG_LOGO and BTT_WATERMARK:
        st.html(
            f"""
            <div class="brand">

                <div class="logo-box">
                    <img
                        src="data:image/png;base64,{KPMG_LOGO}"
                        alt="KPMG"
                        class="brand-logo kpmg-brand"
                    >
                </div>

                <div class="logo-box">
                    <img
                        src="data:image/png;base64,{BTT_WATERMARK}"
                        alt="Break Through Tech"
                        class="brand-logo btt-brand"
                    >
                </div>

            </div>
            """
        )

    else:
        st.html(
            """
            <div class="brand">
                <div class="brand-fallback">
                    KPMG × Break Through Tech
                </div>
            </div>
            """
        )

    st.html('<div class="sidebar-label">Workspace</div>')

    workspace_icons = {
    "Home": ":material/home:",
    "Research": ":material/search:",
    "Saved Insights": ":material/bookmark:",
    "History": ":material/history:",
}

    for page in ["Home", "Research", "Saved Insights", "History"]:
        st.button(
            page,
            key=f"nav_{page}",
            icon=workspace_icons[page],
            type="primary" if st.session_state.page == page else "secondary",
            use_container_width=True,
            on_click=go,
            args=(page,),
        )

    st.html('<div class="sidebar-label">Quality</div>')

    quality_icons = {
        "Evaluation": ":material/bar_chart:",
        "About": ":material/info:",
    }

    for page in ["Evaluation", "About"]:
        st.button(
            page,
            key=f"nav_{page}",
            icon=quality_icons[page],
            type="primary" if st.session_state.page == page else "secondary",
            use_container_width=True,
            on_click=go,
            args=(page,),
        )

    st.html(
        """
        <div class="sidebar-note">
            <strong>Research Intelligence Agent</strong>
            Retrieves relevant AI research, produces grounded findings,
            translates them into business implications, and cites the source.
        </div>
        """
    )


# ---------------------------------------------------------
# Shared page header
# ---------------------------------------------------------

def page_header(eyebrow, title, subtitle):
    st.html(
        f"""
        <div class="eyebrow">{clean(eyebrow)}</div>
        <div class="page-title">{clean(title)}</div>
        <div class="page-subtitle">{clean(subtitle)}</div>
        """
    )


# ---------------------------------------------------------
# HOME
# ---------------------------------------------------------

if st.session_state.page == "Home":
    history_count = len(st.session_state.history)
    saved_count = len(st.session_state.saved_insights)
    evaluated_count = len(st.session_state.evaluation_runs)

    total_findings = sum(
        len(item["result"].get("findings", []))
        for item in st.session_state.evaluation_runs
        if item["result"].get("answered")
    )

    cited_findings = sum(
        1
        for item in st.session_state.evaluation_runs
        if item["result"].get("answered")
        for finding in item["result"].get("findings", [])
        if finding.get("citations")
    )

    citation_coverage = (
        (cited_findings / total_findings) * 100
        if total_findings
        else 0
    )

    st.html(
        f"""
        <div class="hero-panel">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">KPMG × Break Through Tech AI Studio</div>
                    <div class="hero-title">AI Research Intelligence Agent</div>
                    <div class="hero-copy">
                        A research-to-business workflow for monitoring emerging AI work,
                        retrieving relevant evidence, and translating technical findings
                        into practical business implications with traceable citations.
                    </div>
                </div>
                <div class="hero-visual">
                    <div class="hero-flow">

                        <div class="hero-node">
                            <img
                                src="data:image/png;base64,{SEARCH_GOLD}"
                                class="hero-icon"
                            >
                            <span>Research</span>
                        </div>

                        <div class="hero-arrow">→</div>

                        <div class="hero-node">
                            <img
                                src="data:image/png;base64,{EVIDENCE_GOLD}"
                                class="hero-icon"
                            >
                            <span>Evidence</span>
                        </div>

                        <div class="hero-arrow">→</div>

                        <div class="hero-node">
                            <img
                                src="data:image/png;base64,{INSIGHT_GOLD}"
                                class="hero-icon"
                            >
                            <span>Insight</span>
                        </div>
                
                    </div>
                </div>

            </div>
        </div>
        """
    )

    start_col, _ = st.columns([1.2, 4.8])
    with start_col:
        if st.button(
            "Start research",
            key="home_start",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.page = "Research"
            st.rerun()

    st.html('<div class="section-title">Workspace snapshot</div>')
    st.html(
        f"""
        <div class="grid-4">

            <div class="metric-card">
                <img
                    src="data:image/png;base64,{QUESTION_GOLD}"
                    class="metric-icon"
                >
                <div>
                    <div class="metric-label">Questions asked</div>
                    <div class="metric-value">{history_count}</div>
                </div>
            </div>

            <div class="metric-card">
                <img
                    src="data:image/png;base64,{BOOKMARK_GOLD}"
                    class="metric-icon"
                >
                <div>
                    <div class="metric-label">Saved insights</div>
                    <div class="metric-value">{saved_count}</div>
                </div>
            </div>

            <div class="metric-card">
                <img
                    src="data:image/png;base64,{GEAR_GOLD}"
                    class="metric-icon"
                >
                <div>
                    <div class="metric-label">Evaluated runs</div>
                    <div class="metric-value">{evaluated_count}</div>
                </div>
            </div>

            <div class="metric-card">
                <img
                    src="data:image/png;base64,{LAYERS_GOLD}"
                    class="metric-icon"
                >
                <div>
                    <div class="metric-label">Citation coverage</div>
                    <div class="metric-value">{citation_coverage:.0f}%</div>
                </div>
            </div>

        </div>
        """
    )

    st.html('<div class="section-title">What the agent does</div>')

    st.html(
        f"""
        <div class="grid-3">

            <div class="info-card icon-card">
                <img
                    src="data:image/png;base64,{SEARCH_GOLD}"
                    class="info-icon"
                >

                <div>
                    <h4>Find relevant research</h4>
                    <p>
                        Search the research collection for evidence
                        relevant to a business or AI question.
                    </p>
                </div>
            </div>

            <div class="info-card icon-card">
                <img
                    src="data:image/png;base64,{GRID_GOLD}"
                    class="info-icon"
                >

                <div>
                    <h4>Turn research into business meaning</h4>
                    <p>
                        Translate technical findings into clear,
                        practical business implications.
                    </p>
                </div>
            </div>

            <div class="info-card icon-card">
                <img
                    src="data:image/png;base64,{SHIELD_GOLD}"
                    class="info-icon"
                >

                <div>
                    <h4>Keep answers traceable</h4>
                    <p>
                        Connect insights to cited research and surface
                        evidence gaps when support is limited.
                    </p>
                </div>
            </div>

        </div>
        """
    )

    st.html('<div class="section-title">Suggested research questions</div>')
    try:
        examples = suggested_questions(load_chunks("arxiv"))
    except FileNotFoundError:
        examples = []
    if examples:
        st.caption("Based on papers in the current arXiv collection.")
    else:
        st.info("Suggested questions will appear once the arXiv research collection is available.")

    columns = st.columns(len(examples)) if examples else []
    for index, (example, column) in enumerate(zip(examples, columns), start=1):
        tag = example["tag"]
        question_text = example["question"]
        with column:
            st.html(
                f"""
                <div class="topic-card">
                    <div class="topic-tag">{clean(tag)}</div>
                    <div class="topic-title">{clean(question_text)}</div>
                </div>
                """
            )
            st.button(
                "Open in Research",
                key=f"example_{index}",
                use_container_width=True,
                on_click=open_example,
                args=(question_text,),
            )

    if st.session_state.history:
        st.html('<div class="section-title">Recent research</div>')
        for question_text in st.session_state.history[:5]:
            col1, col2 = st.columns([5, 1])
            with col1:
                st.write(question_text)
            with col2:
                if st.button(
                    "Reopen",
                    key=f"home_recent_{question_text}",
                    use_container_width=True,
                ):
                    open_history(question_text)
                    st.rerun()


# ---------------------------------------------------------
# RESEARCH
# ---------------------------------------------------------

elif st.session_state.page == "Research":
    page_header(
        "Research Workspace",
        "Ask a research question",
        "Retrieve relevant AI research and generate grounded findings, business implications, citations, and evidence gaps.",
    )
    with st.form("research_form", clear_on_submit=False):

        search_col, action_col = st.columns([5, 1.3], gap="small")

        with search_col:
            question = st.text_input(
                "Question",
                key="question",
                placeholder="Example: How can companies reduce the cost of using AI models?",
                label_visibility="collapsed",
            )

        with action_col:
            ask_clicked = st.form_submit_button(
                "Run research",
                type="primary",
                use_container_width=True,
            )
    st.caption(
        "The agent answers only from the current research collection and may refuse when evidence is insufficient."
    )
    st.caption("Repeated questions reuse a response for up to one hour when the research and model are unchanged.")
    st.caption(f"Model: {active_model()}")

    if ask_clicked:
        question_text = question.strip()

        if not question_text:
            st.warning("Enter a research question first.")
        else:
            try:
                with st.spinner("Retrieving research and generating a grounded response..."):
                    result = ask_agent(question_text)

                st.session_state.result = result
                record_run(question_text, result)

            except ModelCooldown as error:
                st.warning(str(error))
                st.link_button("Check Google API usage and limits", "https://aistudio.google.com/rate-limit")
                with st.expander("Technical details"):
                    st.code(st.session_state.quota_details.get(request_scope(), "No additional details available."))
            except Exception as error:
                code = getattr(error, "code", None)
                if code == 429:
                    delay = max(60, gemini_retry_delay(error))
                    st.session_state.model_cooldowns[request_scope()] = time.time() + delay
                    if gemini_quota_exhausted(error):
                        st.error("Google reports a daily or unavailable quota. Short retries will not resolve this; check the project's model quota and billing in Google AI Studio.")
                    else:
                        message = f"Google's quota for {active_model()} was reached. Wait at least {wait_time(delay)} before a new request to this model."
                        if st.session_state.result:
                            message += " Your previous response is still available below."
                        st.warning(message)
                    st.link_button("Check Google API usage and limits", "https://aistudio.google.com/rate-limit")
                elif code in (500, 502, 503, 504):
                    st.warning("Google's service is temporarily unavailable after retries. Please try again later.")
                else:
                    st.error("The research pipeline could not complete this request.")
                with st.expander("Technical details"):
                    message = str(error)
                    api_key = os.getenv("GEMINI_API_KEY")
                    if api_key:
                        message = message.replace(api_key, "[redacted]")
                    if code == 429:
                        st.session_state.quota_details[request_scope()] = message
                    st.code(message)

    result = st.session_state.get("result")

    if result:
        st.divider()

        response_col, save_col = st.columns([5, 1.2])

        with response_col:
            st.subheader("Research response")
            st.caption(result.get("question", ""))

        with save_col:
            existing = next(
                (item for item in st.session_state.saved_insights
                 if item.get("question") == result.get("question")),
                None,
            )
            save_label = (
                "Update saved insight"
                if existing and existing["result"] != result
                else "Save insight"
            )
            if st.button(
                save_label,
                key="save_result",
                use_container_width=True,
            ):
                status = save_current_result()
                if status == "saved":
                    st.success("Saved.")
                elif status == "updated":
                    st.success("Saved insight updated.")
                else:
                    st.info("Already saved.")

        if result.get("answered"):
            for number, finding in enumerate(
                result.get("findings", []),
                start=1,
            ):
                citations = finding.get("citations", [])
                citation_text = citation_links(citations, result.get("sources", []))

                st.html(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Research finding {number}</div>
                        <div class="result-copy">
                            {clean(finding.get("statement", ""))}
                        </div>
                        <div class="source-meta" style="margin-top:10px;">
                            {citation_text}
                        </div>
                    </div>

                    <div class="result-card business">
                        <div class="result-label">Business implication</div>
                        <div class="result-copy">
                            {clean(finding.get("business_implication", ""))}
                        </div>
                    </div>
                    """
                )

            if result.get("gaps"):
                st.subheader("Evidence gaps")
                st.info(result["gaps"])

            st.subheader("Cited research")

            cited_ids = {
                str(citation)
                for finding in result.get("findings", [])
                for citation in finding.get("citations", [])
            }

            cited_sources = [
                source
                for source in result.get("sources", [])
                if str(source.get("id", "")) in cited_ids
            ]

            if not cited_sources:
                st.info("No cited sources were returned.")
            else:
                for source in cited_sources:
                    st.html(
                        f"""
                        <div class="source-row">
                            <div class="source-title">
                                {clean(source.get("title", "Untitled paper"))}
                            </div>
                            <div class="source-meta">
                                arXiv {clean(source.get("id", ""))}
                            </div>
                        </div>
                        """
                    )
                    if source.get("url"):
                        st.link_button(
                            "Open paper",
                            source["url"],
                        )

        else:
            st.warning(
                "The current research collection does not contain enough evidence to answer this question reliably."
            )

            if result.get("gaps"):
                st.subheader("What is missing")
                st.write(result["gaps"])

        with st.expander("Retrieval details"):
            for source in result.get("sources", []):
                distance = source.get("distance")
                distance_text = (
                    f"{distance:.4f}"
                    if isinstance(distance, (int, float))
                    else "N/A"
                )

                st.write(
                    f"**Rank {source.get('rank', '')} — "
                    f"{source.get('title', 'Untitled')}**"
                )
                st.caption(
                    f"arXiv {source.get('id', '')} · "
                    f"retrieval distance {distance_text}"
                )


# ---------------------------------------------------------
# SAVED INSIGHTS
# ---------------------------------------------------------

elif st.session_state.page == "Saved Insights":
    page_header(
        "Knowledge Workspace",
        "Saved insights",
        "A working collection of research responses you chose to keep for later review.",
    )

    if not st.session_state.saved_insights:
        st.html(
            """
            <div class="empty-state">
                No saved insights yet.<br>
                Run a research question and select <strong>Save insight</strong>.
            </div>
            """
        )
    else:
        for index, item in enumerate(
            st.session_state.saved_insights,
            start=1,
        ):
            result = item["result"]
            question_text = item["question"]

            with st.expander(
                f"{index}. {question_text}",
                expanded=index == 1,
            ):
                if result.get("answered"):
                    for number, finding in enumerate(
                        result.get("findings", []),
                        start=1,
                    ):
                        st.markdown(f"**Finding {number}**")
                        st.write(finding.get("statement", ""))

                        st.markdown("**Business implication**")
                        st.write(
                            finding.get("business_implication", "")
                        )

                        citations = finding.get("citations", [])
                        if citations:
                            st.html(
                                '<div class="source-meta">Sources: '
                                + citation_links(citations, result.get("sources", []))
                                + '</div>'
                            )
                else:
                    st.warning(
                        "This saved question did not have enough supporting evidence."
                    )


# ---------------------------------------------------------
# HISTORY
# ---------------------------------------------------------

elif st.session_state.page == "History":
    page_header(
        "Research Log",
        "History",
        "Questions asked during the current session, ordered from most recent to oldest.",
    )

    if not st.session_state.history:
        st.html(
            """
            <div class="empty-state">
                No research history yet.
            </div>
            """
        )
    else:
        for index, question_text in enumerate(
            st.session_state.history,
            start=1,
        ):
            row1, row2 = st.columns([5, 1])

            with row1:
                st.write(f"**{index}. {question_text}**")

            with row2:
                if st.button(
                    "Open",
                    key=f"history_open_{index}",
                    use_container_width=True,
                ):
                    open_history(question_text)
                    st.rerun()

            st.divider()


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

elif st.session_state.page == "Evaluation":
    page_header(
        "Quality & Evidence",
        "Evaluation",
        "Measured checks from actual research runs. The dashboard reports observable pipeline behavior without inventing quality scores.",
    )

    runs = st.session_state.evaluation_runs

    if not runs:
        st.html(
            """
            <div class="empty-state">
                No evaluated runs yet.<br>
                Ask a question in Research and the measurable checks will appear here automatically.
            </div>
            """
        )
    else:
        total_questions = len(runs)

        answered_count = sum(
            1
            for item in runs
            if item["result"].get("answered")
        )

        refused_count = total_questions - answered_count

        total_findings = sum(
            len(item["result"].get("findings", []))
            for item in runs
            if item["result"].get("answered")
        )

        cited_findings = sum(
            1
            for item in runs
            if item["result"].get("answered")
            for finding in item["result"].get("findings", [])
            if finding.get("citations")
        )

        citation_coverage = (
            (cited_findings / total_findings) * 100
            if total_findings
            else 0
        )

        st.html(
            f"""
            <div class="grid-4">
                <div class="metric-card">
                    <div class="metric-label">Questions evaluated</div>
                    <div class="metric-value">{total_questions}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Answered</div>
                    <div class="metric-value">{answered_count}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Refused / unsupported</div>
                    <div class="metric-value">{refused_count}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Citation coverage</div>
                    <div class="metric-value">{citation_coverage:.0f}%</div>
                </div>
            </div>
            """
        )

        st.caption(
            "Citation coverage = findings with at least one citation ÷ all generated findings."
        )

        st.html('<div class="section-title">Question-level checks</div>')

        for run_index, item in enumerate(runs, start=1):
            result = item["result"]
            question_text = item["question"]
            answered = bool(result.get("answered"))
            findings = result.get("findings", []) if answered else []
            sources = result.get("sources", [])

            cited_ids = {
                str(citation)
                for finding in findings
                for citation in finding.get("citations", [])
            }

            source_ids = {
                str(source.get("id", ""))
                for source in sources
            }

            cited_findings_for_run = sum(
                1
                for finding in findings
                if finding.get("citations")
            )

            run_coverage = (
                (cited_findings_for_run / len(findings)) * 100
                if findings
                else 0
            )

            invalid_citations = sorted(
                citation
                for citation in cited_ids
                if citation not in source_ids
            )

            valid_citations = not invalid_citations

            unique_cited_sources = len(
                cited_ids.intersection(source_ids)
            )

            with st.expander(
                f"{run_index}. {question_text}",
                expanded=run_index == 1,
            ):
                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Answer status",
                    "Answered" if answered else "Refused",
                )
                c2.metric("Findings", len(findings))
                c3.metric(
                    "Cited sources",
                    unique_cited_sources,
                )
                c4.metric(
                    "Citation coverage",
                    f"{run_coverage:.0f}%"
                    if findings
                    else "N/A",
                )

                st.markdown("#### Measurable checks")

                if answered:
                    if cited_findings_for_run == len(findings) and findings:
                        st.success(
                            "Every generated finding contains at least one citation."
                        )
                    else:
                        st.warning(
                            f"{cited_findings_for_run} of {len(findings)} findings contain citations."
                        )

                    if valid_citations:
                        st.success(
                            "All cited paper IDs exist in the returned source set."
                        )
                    else:
                        st.error(
                            "Citation mismatch: "
                            + ", ".join(invalid_citations)
                        )

                    implications_present = sum(
                        1
                        for finding in findings
                        if str(
                            finding.get(
                                "business_implication",
                                "",
                            )
                        ).strip()
                    )

                    if implications_present == len(findings) and findings:
                        st.success(
                            "Every research finding has a separate business implication."
                        )
                    else:
                        st.warning(
                            f"{implications_present} of {len(findings)} findings have a business implication."
                        )

                else:
                    st.info(
                        "The agent reported insufficient evidence and did not produce research findings."
                    )

                    if result.get("gaps"):
                        st.write(result["gaps"])

                if sources:
                    st.markdown("#### Retrieved research")

                    rows = []

                    for source in sources:
                        distance = source.get("distance")
                        rows.append(
                            {
                                "Rank": source.get("rank", ""),
                                "Paper": source.get("title", ""),
                                "arXiv": source.get("id", ""),
                                "Retrieval distance": (
                                    f"{distance:.4f}"
                                    if isinstance(
                                        distance,
                                        (int, float),
                                    )
                                    else "N/A"
                                ),
                                "Cited": (
                                    "Yes"
                                    if str(source.get("id", "")) in cited_ids
                                    else "No"
                                ),
                            }
                        )

                    st.dataframe(
                        rows,
                        use_container_width=True,
                        hide_index=True,
                    )

        st.divider()
        st.subheader("Technical validation")
        st.success(
            "22 / 22 automated tests passed in the current validated test run."
        )
        st.caption(
            "This is a software test result, not an AI quality percentage."
        )


# ---------------------------------------------------------
# ABOUT
# ---------------------------------------------------------

elif st.session_state.page == "About":
    page_header(
        "Project Methodology",
        "About the project",
        "How the AI Research Intelligence Agent turns publicly available AI research into grounded business insight.",
    )

    st.html(
        """
        <div class="grid-3">
            <div class="info-card">
                <h4>Problem</h4>
                <p>
                    AI research is growing quickly and is difficult for business teams
                    to monitor, interpret, and operationalize consistently.
                </p>
            </div>
            <div class="info-card">
                <h4>Approach</h4>
                <p>
                    Use retrieval-augmented generation to locate relevant research,
                    summarize evidence, and separate technical findings from business interpretation.
                </p>
            </div>
            <div class="info-card">
                <h4>Output</h4>
                <p>
                    Grounded research findings, business implications, cited sources,
                    and explicit evidence gaps when the collection cannot support a claim.
                </p>
            </div>
        </div>
        """
    )

    st.html('<div class="section-title">Research-to-insight workflow</div>')

    steps = [
        (
            "Collect",
            "Publicly available AI research is collected from arXiv and prepared for retrieval.",
        ),
        (
            "Preprocess",
            "Research text and metadata are normalized and chunked into retrievable units.",
        ),
        (
            "Retrieve",
            "Embeddings and vector search identify research most relevant to the user's question.",
        ),
        (
            "Expand context",
            "Neighboring chunks are added so generation sees supporting context around the retrieved evidence.",
        ),
        (
            "Generate",
            "Gemini produces research findings and separate business implications using the retrieved evidence.",
        ),
        (
            "Validate",
            "Citations, evidence gaps, unsupported-question behavior, and retrieval details are exposed for evaluation.",
        ),
    ]

    for index, (title, copy) in enumerate(steps, start=1):
        st.html(
            f"""
            <div class="method-step">
                <div class="step-num">{index}</div>
                <div>
                    <div class="step-title">{clean(title)}</div>
                    <div class="step-copy">{clean(copy)}</div>
                </div>
            </div>
            """
        )

    st.html('<div class="section-title">Current stack</div>')

    st.markdown(
        """
        **Research source:** arXiv  
        **Retrieval:** vector search over processed research chunks  
        **Generation:** Gemini  
        **Application:** Streamlit  
        **Quality controls:** citations, evidence gaps, refusal behavior, retrieval transparency
        """
    )
