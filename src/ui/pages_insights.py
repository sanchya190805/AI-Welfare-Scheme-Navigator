"""Data Quality & Knowledge Base Insights page."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.theme import PALETTE, apply_plotly_theme, render_kpi_card, render_page_header


def render_insights_page(diagnostics: dict) -> None:
    """Render knowledge base quality metrics, chunk analytics, and TF-IDF insights."""
    render_page_header(
        kicker="Data Quality & Corpus Diagnostics",
        title="Data Insights & Knowledge Base Audit",
        subtitle=(
            "Live inspection of indexed files, chunk sizing, metadata completeness, TF-IDF keyword signals, "
            "and similarity redundancy across the welfare scheme corpus."
        ),
    )

    formats_str = ", ".join(f"{k}: {v}" for k, v in diagnostics["formats"].items()) or "None"
    manifest = diagnostics.get("manifest")
    last_indexed = (
        manifest["indexed_at_utc"][:19].replace("T", " ") + " UTC"
        if manifest and "indexed_at_utc" in manifest
        else "Not recorded (legacy index)"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Documents Indexed", diagnostics["total_source_files"], f"Formats: {formats_str}")
    with c2:
        render_kpi_card(
            "Schemes Covered",
            f"{diagnostics['total_schemes_covered']} / {diagnostics['total_registered_schemes']}",
            f"{diagnostics['sample_summary_count']} sample summaries",
        )
    with c3:
        render_kpi_card(
            "Generated Chunks",
            diagnostics["total_chunks"],
            f"Avg {diagnostics['avg_chunk_chars']:.1f} chars ({diagnostics['avg_chunk_words']:.1f} words)",
        )
    with c4:
        render_kpi_card("Last Indexed", last_indexed, "Manifest status")

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    q1, q2, q3 = st.columns(3)
    q1.metric("Missing Required Metadata", diagnostics["missing_metadata_count"])
    q2.metric(
        "Chunks Without PDF Page #",
        diagnostics["chunks_without_page_number"],
        help="Plain .txt sample summaries do not contain PDF page metadata.",
    )
    q3.metric("Exact Duplicate Chunks", diagnostics["exact_duplicate_chunks"])

    if diagnostics["sample_summary_count"] > 0:
        st.info(
            f"{diagnostics['sample_summary_count']} of {diagnostics['total_source_files']} source files are starter sample summaries (.txt) "
            "without page numbers. Replacing them with official scheme PDFs enables page-level citations."
        )

    coverage_df: pd.DataFrame = diagnostics["coverage_df"]
    chunks_df: pd.DataFrame = diagnostics["chunks_df"]
    top_terms_df: pd.DataFrame = diagnostics.get("top_terms_df", pd.DataFrame())

    col_l, col_r = st.columns(2)
    with col_l:
        if not coverage_df.empty:
            fig_cov = px.bar(
                coverage_df.sort_values("Words", ascending=True),
                x="Words",
                y="Source File",
                color="Chunks",
                orientation="h",
                text="Words",
                title="Document-Wise Word & Chunk Coverage",
                labels={"Words": "Word Count", "Source File": "Source Document", "Chunks": "Chunks"},
                color_continuous_scale=["#8AB0AB", PALETTE["navy"]],
            )
            fig_cov.update_traces(
                texttemplate="%{text} words",
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=PALETTE["text"], size=11),
            )
            fig_cov.update_xaxes(title_text="Word Count", range=[0, float(coverage_df["Words"].max()) * 1.28])
            fig_cov.update_yaxes(title_text="Source File")
            st.plotly_chart(apply_plotly_theme(fig_cov, height=360), width="stretch")

    with col_r:
        if not chunks_df.empty:
            fig_hist = px.histogram(
                chunks_df,
                x="char_count",
                nbins=10,
                text_auto=True,
                title="Chunk Size Distribution (Characters)",
                labels={"char_count": "Characters per Chunk", "count": "Number of Chunks"},
                color_discrete_sequence=[PALETTE["teal"]],
            )
            fig_hist.update_traces(textfont=dict(color=PALETTE["text"], size=11))
            fig_hist.update_xaxes(title_text="Chunk Size (Characters)")
            fig_hist.update_yaxes(title_text="Number of Chunks", dtick=1)
            st.plotly_chart(apply_plotly_theme(fig_hist, height=360), width="stretch")

    st.subheader("Document-Wise Coverage Table")
    st.dataframe(coverage_df, width="stretch", hide_index=True)

    if not top_terms_df.empty:
        st.subheader("Top TF-IDF Domain Terms per Source Document")
        st.caption("Computed dynamically from the indexed corpus using scikit-learn TfidfVectorizer.")
        st.dataframe(top_terms_df, width="stretch", hide_index=True)

    st.subheader("Near-Duplicate Chunk Analysis (TF-IDF Cosine >= 0.80)")
    near_dups = diagnostics["near_duplicate_pairs"]
    if near_dups:
        st.dataframe(pd.DataFrame(near_dups), width="stretch", hide_index=True)
    else:
        st.success("No duplicate or highly redundant chunks (cosine similarity >= 0.80) detected across the corpus.")

    st.subheader("Chunk Metadata & Content Inspector")
    st.dataframe(chunks_df, width="stretch", hide_index=True)
