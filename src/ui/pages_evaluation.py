"""Retrieval Evaluation & IR Benchmarking page."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.evaluation import evaluate_retriever, load_eval_dataset
from src.rag_engine import WelfareRAG
from src.ui.theme import PALETTE, apply_plotly_theme, render_kpi_card, render_page_header


def render_evaluation_page(rag: WelfareRAG | None, rag_error: str | None) -> None:
    """Render live Information Retrieval benchmarking across Dense, BM25, and Hybrid (RRF)."""
    render_page_header(
        kicker="Information Retrieval Benchmarking",
        title="Retrieval Evaluation & Latency Analysis",
        subtitle=(
            "Live evaluation comparing Dense (FAISS), Sparse (BM25), and Hybrid (Reciprocal Rank Fusion) "
            "on a manually verified query-document relevance dataset."
        ),
    )

    if rag_error or rag is None:
        st.error(f"Retriever unavailable: {rag_error}")
        return

    meta, eval_queries = load_eval_dataset()
    st.info(
        f"**Evaluation Dataset:** `{meta['dataset_name']}` ({len(eval_queries)} queries). "
        f"{meta['note']}"
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    k_val = c1.selectbox("Cutoff K", [1, 3, 5], index=1)
    run_btn = c2.button("Run Live Benchmark", type="primary", width="stretch")
    c3.caption(
        f"Indexed corpus: {len(rag.retriever.sources)} source documents, "
        f"{len(rag.retriever.corpus_documents)} chunks."
    )

    state_key = f"eval_results_k_{k_val}"
    if run_btn or state_key not in st.session_state:
        with st.spinner(f"Running Dense, BM25, and Hybrid RRF evaluation at K={k_val}..."):
            st.session_state[state_key] = evaluate_retriever(rag.retriever, queries=eval_queries, k=k_val)

    results = st.session_state[state_key]
    summary_df = results["summary_df"]
    per_query_df = results["per_query_df"]

    best_row = summary_df.sort_values(["MRR", "Mean Recall@K"], ascending=False).iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Queries Evaluated", len(eval_queries), f"Cutoff K = {k_val}")
    with m2:
        render_kpi_card("Top MRR Method", best_row["Retrieval Method"], f"MRR = {best_row['MRR']:.4f}")
    with m3:
        render_kpi_card(
            "Best Recall@K",
            f"{summary_df['Mean Recall@K'].max():.4f}",
            f"Hit Rate max = {summary_df['Hit Rate@K'].max():.4f}",
        )
    with m4:
        render_kpi_card("Indexed Chunks", results["total_indexed_chunks"], f"{results['total_indexed_sources']} source files")

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)
    st.subheader(f"Retrieval Method Comparison (K = {k_val})")
    clean_summary = summary_df.drop(columns=["mode_key"])
    st.dataframe(clean_summary, width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        melted = summary_df.melt(
            id_vars=["Retrieval Method"],
            value_vars=["Mean Precision@K", "Mean Recall@K", "MRR", "Hit Rate@K"],
            var_name="Metric",
            value_name="Score",
        )
        fig_metrics = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Retrieval Method",
            barmode="group",
            text="Score",
            title=f"IR Quality Metrics by Retrieval Method (K = {k_val})",
            labels={"Metric": "Evaluation Metric", "Score": "Score (0 to 1)"},
            color_discrete_sequence=[PALETTE["slate"], "#7FA8A6", PALETTE["navy"]],
        )
        fig_metrics.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=PALETTE["text"], size=10),
        )
        fig_metrics.update_xaxes(title_text="Evaluation Metric")
        fig_metrics.update_yaxes(title_text="Score", range=[0, 1.18])
        st.plotly_chart(apply_plotly_theme(fig_metrics, height=360), width="stretch")

    with col_right:
        lat_melted = summary_df.melt(
            id_vars=["Retrieval Method"],
            value_vars=["Avg Latency (ms)", "P95 Latency (ms)"],
            var_name="Stat",
            value_name="Milliseconds",
        )
        fig_lat = px.bar(
            lat_melted,
            x="Retrieval Method",
            y="Milliseconds",
            color="Stat",
            barmode="group",
            text="Milliseconds",
            title="Measured Retrieval Latency (ms)",
            labels={"Retrieval Method": "Retriever", "Milliseconds": "Latency (ms)"},
            color_discrete_sequence=[PALETTE["teal"], PALETTE["navy"]],
        )
        fig_lat.update_traces(
            texttemplate="%{text:.2f} ms",
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=PALETTE["text"], size=10),
        )
        fig_lat.update_xaxes(title_text="Retrieval Method")
        fig_lat.update_yaxes(title_text="Latency (ms)", range=[0, max(float(lat_melted["Milliseconds"].max()) * 1.25, 1.0)])
        st.plotly_chart(apply_plotly_theme(fig_lat, height=360), width="stretch")

    st.subheader("Query-Wise Retrieval Breakdown")
    filter_col1, filter_col2 = st.columns(2)
    mode_filter = filter_col1.multiselect(
        "Filter by Retrieval Method",
        summary_df["Retrieval Method"].tolist(),
        default=summary_df["Retrieval Method"].tolist(),
    )
    cat_filter = filter_col2.multiselect(
        "Filter by Query Category",
        sorted(per_query_df["Category"].unique().tolist()),
    )

    filtered_q = per_query_df[per_query_df["Mode"].isin(mode_filter)]
    if cat_filter:
        filtered_q = filtered_q[filtered_q["Category"].isin(cat_filter)]

    clean_q = filtered_q.drop(columns=["mode_key"])
    st.dataframe(clean_q, width="stretch", hide_index=True)

    st.download_button(
        "Export Benchmark Results CSV",
        data=clean_q.to_csv(index=False).encode("utf-8"),
        file_name=f"retrieval_benchmark_k{k_val}.csv",
        mime="text/csv",
    )
