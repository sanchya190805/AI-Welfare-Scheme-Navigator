"""AI Welfare Scheme Navigator — Enterprise Welfare Intelligence Platform."""
from __future__ import annotations

import streamlit as st

from src.analytics import compute_kb_diagnostics
from src.config import APP_BRAND_NAME, APP_SUBTITLE, DATA_DIR, DB_DIR, get_groq_api_key
from src.rag_engine import WelfareRAG
from src.ui.pages_assistant import render_assistant_page
from src.ui.pages_eligibility import render_eligibility_page
from src.ui.pages_evaluation import render_evaluation_page
from src.ui.pages_explorer import render_explorer_page
from src.ui.pages_insights import render_insights_page
from src.ui.pages_knowledge_base import render_knowledge_base_page
from src.ui.pages_overview import render_overview_page
from src.ui.theme import inject_theme

PAGES = [
    "Overview",
    "Scheme Explorer",
    "Eligibility Analyzer",
    "AI Scheme Assistant",
    "Data Insights",
    "Retrieval Evaluation",
    "Knowledge Base",
]

st.set_page_config(
    page_title=APP_BRAND_NAME,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_resource(show_spinner="Loading embeddings, FAISS index, and BM25 index...")
def load_rag_pipeline() -> WelfareRAG:
    return WelfareRAG()


def _data_fingerprint() -> tuple[tuple[str, int], ...]:
    """Track file changes in data/ and vectorstore/ so dashboard updates dynamically."""
    entries: list[tuple[str, int]] = []
    for folder in (DATA_DIR, DB_DIR):
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.is_file():
                    entries.append((str(p), p.stat().st_mtime_ns))
    return tuple(entries)


@st.cache_data(show_spinner=False)
def load_diagnostics(fingerprint: tuple[tuple[str, int], ...]) -> dict:
    return compute_kb_diagnostics()


def clear_all_caches() -> None:
    load_rag_pipeline.clear()
    load_diagnostics.clear()


if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"


def navigate_to(page_name: str, scheme_id: str | None = None) -> None:
    """Navigate cleanly between modules with optional pre-selected scheme context."""
    if scheme_id:
        st.session_state["preselected_scheme_id"] = scheme_id
    if page_name in PAGES:
        st.session_state.active_page = page_name
        st.rerun()


diagnostics = load_diagnostics(_data_fingerprint())
groq_ready = get_groq_api_key() is not None

with st.sidebar:
    st.markdown(f"## {APP_BRAND_NAME}")
    st.caption(APP_SUBTITLE)
    st.markdown("---")

    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.active_page),
        label_visibility="collapsed",
    )
    if selected_page != st.session_state.active_page:
        st.session_state.active_page = selected_page

    st.markdown("---")
    idx_status = "Indexed" if diagnostics["index_exists"] else "Rebuild Needed"
    llm_status = "Groq Key Configured" if groq_ready else "Groq Key Missing"
    st.markdown(
        f"""
        <div class="wiq-sidebar-status">
            <strong>Platform Status</strong><br/>
            Schemes: {diagnostics['total_schemes_covered']} / {diagnostics['total_registered_schemes']}<br/>
            Chunks: {diagnostics['total_chunks']} ({idx_status})<br/>
            LLM: {llm_status}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.caption("Always verify final scheme terms on official government portals.")

rag_instance: WelfareRAG | None = None
rag_load_error: str | None = None
if st.session_state.active_page in {"AI Scheme Assistant", "Retrieval Evaluation"}:
    try:
        rag_instance = load_rag_pipeline()
    except Exception as exc:
        rag_load_error = str(exc)

page = st.session_state.active_page
if page == "Overview":
    render_overview_page(diagnostics, on_navigate=navigate_to)
elif page == "Scheme Explorer":
    render_explorer_page(diagnostics, on_navigate=navigate_to)
elif page == "Eligibility Analyzer":
    render_eligibility_page()
elif page == "AI Scheme Assistant":
    render_assistant_page(rag_instance, rag_load_error)
elif page == "Data Insights":
    render_insights_page(diagnostics)
elif page == "Retrieval Evaluation":
    render_evaluation_page(rag_instance, rag_load_error)
elif page == "Knowledge Base":
    render_knowledge_base_page(diagnostics, on_reindexed=clear_all_caches)
