"""AI Scheme Assistant & Hybrid Retrieval Insights page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import get_groq_api_key
from src.rag_engine import RAGResult, WelfareRAG
from src.retrieval import RetrievalMode
from src.scheme_catalog import load_dynamic_schemes
from src.ui.theme import render_page_header

SAMPLE_QUESTIONS = [
    "Compare eligibility and monthly payouts between IGNWPS and IGNOAPS.",
    "Which farmers are excluded from PM-KISAN even if they own land?",
    "Can a 72-year-old citizen get Ayushman Bharat coverage regardless of income?",
    "What documents and income brackets apply to PMAY-Urban?",
]


def _render_retrieval_insights(res: RAGResult) -> None:
    """Display transparent retrieval telemetry and per-chunk ranking scores."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Retrieval Mode", res.mode.upper() if res.mode != "hybrid" else "Hybrid (RRF)")
    c2.metric("Chunks Retrieved", len(res.chunks))
    c3.metric("Retrieval Latency", f"{res.retrieval_latency_ms:.1f} ms")
    c4.metric("LLM Latency", f"{res.llm_latency_ms:.1f} ms")

    if not res.chunks:
        st.info("No matching document chunks were retrieved for this query.")
        return

    rows = []
    for idx, ch in enumerate(res.chunks, start=1):
        rows.append(
            {
                "Rank": idx,
                "Source": ch.source,
                "Page": ch.page_number if ch.page_number is not None else "N/A (TXT)",
                "Dense Rank": ch.dense_rank if ch.dense_rank is not None else "-",
                "FAISS Dist": round(ch.dense_distance, 4) if ch.dense_distance is not None else "-",
                "BM25 Rank": ch.sparse_rank if ch.sparse_rank is not None else "-",
                "BM25 Score": round(ch.bm25_score, 4) if ch.bm25_score is not None else "-",
                "RRF / Final Score": round(ch.final_score, 5),
                "Chunk ID": ch.chunk_id,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    for idx, ch in enumerate(res.chunks, start=1):
        page_label = f" — Page {ch.page_number}" if ch.page_number is not None else ""
        with st.expander(f"[{idx}] {ch.source}{page_label} (score: {ch.final_score:.5f})", expanded=False):
            st.text(ch.document.page_content)


def _format_transcript(messages: list[dict[str, str]]) -> str:
    lines = ["# AI Welfare Scheme Navigator — Assistant Transcript", ""]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"### {role}")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


def render_assistant_page(rag: WelfareRAG | None, rag_error: str | None) -> None:
    """Render the Hybrid RAG AI Scheme Assistant and Side-by-Side Retrieval Lab."""
    render_page_header(
        kicker="Hybrid RAG Pipeline",
        title="AI Scheme Assistant & Retrieval Insights",
        subtitle=(
            "Context-grounded Q&A combining Sentence Transformers + FAISS (Dense), Okapi BM25 (Sparse), "
            "Reciprocal Rank Fusion (RRF), and Groq LLM generation."
        ),
    )

    if rag_error or rag is None:
        st.error(f"Retrieval engine could not initialize: {rag_error}")
        st.info("Rebuild the index in the Knowledge Base page or run `python ingest.py`.")
        return

    if not get_groq_api_key():
        st.warning(
            "GROQ_API_KEY is not configured (or is still a placeholder) in `.env`. "
            "Retrieval inspection still works, while LLM answer generation requires a valid key."
        )

    tab_chat, tab_compare = st.tabs(["Grounded Assistant", "Side-by-Side Retriever Comparison Lab"])

    with tab_chat:
        if "assistant_messages" not in st.session_state:
            st.session_state.assistant_messages = []
        if "last_rag_result" not in st.session_state:
            st.session_state.last_rag_result = None

        with st.expander("Retrieval Pipeline Controls", expanded=True):
            c1, c2, c3 = st.columns([1.4, 1, 1.8])
            mode_label = c1.selectbox(
                "Retrieval Method",
                ["Hybrid (RRF)", "Dense (FAISS)", "Sparse (BM25)"],
                help="Compare Dense semantic search, BM25 keyword search, or RRF fusion.",
            )
            mode_map: dict[str, RetrievalMode] = {
                "Hybrid (RRF)": "hybrid",
                "Dense (FAISS)": "dense",
                "Sparse (BM25)": "sparse",
            }
            mode: RetrievalMode = mode_map[mode_label]
            top_k = c2.slider("Top-K Chunks", min_value=2, max_value=10, value=5)

            schemes = load_dynamic_schemes()
            source_options = {s.short_name: s.source_file for s in schemes}
            selected_schemes = c3.multiselect(
                "Restrict to specific schemes (optional)",
                list(source_options.keys()),
            )
            source_filter = {source_options[name] for name in selected_schemes} if selected_schemes else None

        st.caption("Example queries (click to run):")
        q_cols = st.columns(len(SAMPLE_QUESTIONS))
        for i, sq in enumerate(SAMPLE_QUESTIONS):
            if q_cols[i].button(f"Example {i + 1}", help=sq, width="stretch", key=f"sq_{i}"):
                st.session_state["pending_assistant_query"] = sq

        act_l, act_m, act_r = st.columns([4, 1.2, 1])
        with act_m:
            if st.session_state.assistant_messages:
                st.download_button(
                    "Export Chat",
                    data=_format_transcript(st.session_state.assistant_messages).encode("utf-8"),
                    file_name="welfare_assistant_transcript.md",
                    mime="text/markdown",
                    width="stretch",
                )
        with act_r:
            if st.button("Clear Chat", width="stretch"):
                st.session_state.assistant_messages = []
                st.session_state.last_rag_result = None
                st.rerun()

        for msg in st.session_state.assistant_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        pending = st.session_state.pop("pending_assistant_query", None)
        user_query = st.chat_input("Ask a question, compare schemes, or ask a follow-up...")
        active_query = pending or user_query

        if active_query is not None:
            if not active_query.strip():
                st.warning("Please enter a non-empty question.")
            else:
                with st.chat_message("user"):
                    st.markdown(active_query)

                with st.spinner("Retrieving relevant chunks and generating grounded response..."):
                    res = rag.ask_detailed(
                        query=active_query,
                        mode=mode,
                        k=top_k,
                        source_filter=source_filter,
                        chat_history=st.session_state.assistant_messages,
                    )

                st.session_state.assistant_messages.append({"role": "user", "content": active_query})
                st.session_state.last_rag_result = res

                with st.chat_message("assistant"):
                    if res.error:
                        st.error(res.error)
                        fallback = "Retrieved chunks are shown below in Retrieval Insights, but LLM synthesis could not complete."
                        st.info(fallback)
                        st.session_state.assistant_messages.append({"role": "assistant", "content": fallback})
                    else:
                        st.markdown(res.answer)
                        st.session_state.assistant_messages.append({"role": "assistant", "content": res.answer})

        if st.session_state.last_rag_result is not None:
            st.markdown("---")
            st.subheader("Retrieval Insights (Latest Query)")
            _render_retrieval_insights(st.session_state.last_rag_result)

    with tab_compare:
        st.caption(
            "Run the exact same query across Dense (FAISS), Sparse (BM25), and Hybrid (RRF) simultaneously to inspect how RRF combines rankings."
        )
        lab_col1, lab_col2 = st.columns([3, 1])
        lab_query = lab_col1.text_input(
            "Comparison query",
            value="SECC 2011 senior citizens aged 70 Ayushman Vay Vandana",
            key="lab_query",
        )
        lab_k = lab_col2.slider("Top-K", 2, 8, 4, key="lab_k")

        if st.button("Compare All Three Retrievers", type="primary"):
            if not lab_query.strip():
                st.warning("Enter a non-empty query to compare retrievers.")
            else:
                c_dense, c_sparse, c_hybrid = st.columns(3)
                for col, mode_key, title in [
                    (c_dense, "dense", "Dense (FAISS)"),
                    (c_sparse, "sparse", "Sparse (BM25)"),
                    (c_hybrid, "hybrid", "Hybrid (RRF)"),
                ]:
                    resp = rag.retriever.retrieve(lab_query, mode=mode_key, k=lab_k)
                    with col:
                        st.markdown(f"**{title}** ({resp.latency_ms:.2f} ms)")
                        rows = [
                            {
                                "Rank": i,
                                "Source": ch.source,
                                "Score": round(ch.final_score, 4),
                            }
                            for i, ch in enumerate(resp.chunks, start=1)
                        ]
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
