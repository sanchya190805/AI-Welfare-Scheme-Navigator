"""Overview & Practical Welfare Intelligence Dashboard page."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.scheme_catalog import load_dynamic_schemes
from src.ui.theme import (
    PALETTE,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
    render_scheme_card,
)


def render_overview_page(diagnostics: dict, on_navigate: callable) -> None:
    """Render the platform overview, quick scheme directory cards, and analytics charts."""
    render_page_header(
        kicker="Indian Government Welfare Intelligence",
        title="AI Welfare Scheme Navigator",
        subtitle=(
            "Search official government scheme documents, evaluate household eligibility with transparent rules, "
            "and query a hybrid RAG assistant backed by FAISS, BM25, and Reciprocal Rank Fusion."
        ),
    )

    df: pd.DataFrame = diagnostics["schemes_df"]
    if df.empty:
        st.warning("No scheme documents found in `data/`. Add `.txt` or `.pdf` files and rebuild the index.")
        return

    total_schemes = len(df)
    covered_schemes = int(df["source_present"].sum())
    total_chunks = diagnostics["total_chunks"]
    age_ruled = int(df["has_age_rule"].sum())
    income_or_bpl_ruled = int((df["has_income_cap"] | df["bpl_required"].fillna(False)).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Schemes Loaded", f"{covered_schemes} / {total_schemes}", "Parsed live from data/")
    with c2:
        render_kpi_card("Indexed Chunks", total_chunks, f"Avg {diagnostics['avg_chunk_chars']:.0f} chars/chunk")
    with c3:
        render_kpi_card("Age-Conditioned", f"{age_ruled} / {total_schemes}", "Age threshold extracted")
    with c4:
        render_kpi_card("Income / BPL Rules", f"{income_or_bpl_ruled} / {total_schemes}", "Income cap or BPL rule")

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # Practical citizen workflow actions
    nav_cols = st.columns(4)
    with nav_cols[0]:
        if st.button("Check My Eligibility", type="primary", width="stretch"):
            on_navigate("Eligibility Analyzer")
    with nav_cols[1]:
        if st.button("Explore & Compare Schemes", width="stretch"):
            on_navigate("Scheme Explorer")
    with nav_cols[2]:
        if st.button("Ask AI Scheme Assistant", width="stretch"):
            on_navigate("AI Scheme Assistant")
    with nav_cols[3]:
        if st.button("Run Retrieval Benchmark", width="stretch"):
            on_navigate("Retrieval Evaluation")

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    tab_directory, tab_analytics = st.tabs(["Scheme Directory & Quick Finder", "Policy & Benefit Analytics"])

    with tab_directory:
        qf1, qf2 = st.columns([2.2, 1])
        quick_kw = qf1.text_input(
            "Filter by life situation, keyword, or document",
            placeholder="Try: widow, 70, hospital, farmer, scholarship, pucca house, girl child...",
        )
        cat_choice = qf2.selectbox("Policy Category", ["All Categories"] + sorted(df["category"].unique().tolist()))

        schemes = load_dynamic_schemes()
        if cat_choice != "All Categories":
            schemes = tuple(s for s in schemes if s.category == cat_choice)
        if quick_kw.strip():
            needle = quick_kw.strip().lower()
            schemes = tuple(
                s
                for s in schemes
                if needle
                in (
                    f"{s.name} {s.category} {s.beneficiary_group} {s.overview} "
                    f"{s.eligibility_summary} {s.benefits_summary} {' '.join(s.documents_required)}"
                ).lower()
            )

        st.caption(f"Showing {len(schemes)} scheme(s) parsed live from `data/`.")
        if not schemes:
            st.info("No schemes matched your filter. Try clearing the search box or category filter.")
        else:
            for idx in range(0, len(schemes), 2):
                row_cols = st.columns(2)
                for offset in range(2):
                    if idx + offset >= len(schemes):
                        break
                    s = schemes[idx + offset]
                    with row_cols[offset]:
                        render_scheme_card(
                            title=s.name,
                            category=s.category,
                            beneficiary=s.beneficiary_group,
                            benefit_label=s.quantifiable_benefit_label,
                            age_note=s.age_rule_note.split("(")[0].strip(),
                            docs_count=len(s.documents_required),
                            official_portal=", ".join(s.official_sources),
                        )
                        b1, b2 = st.columns(2)
                        if b1.button("View Details", key=f"ov_det_{s.scheme_id}", width="stretch"):
                            on_navigate("Scheme Explorer", scheme_id=s.scheme_id)
                        if b2.button("Check Eligibility", key=f"ov_el_{s.scheme_id}", width="stretch"):
                            on_navigate("Eligibility Analyzer", scheme_id=s.scheme_id)

    with tab_analytics:
        col_left, col_right = st.columns(2)

        with col_left:
            cat_counts = (
                df.groupby("category", as_index=False)
                .agg(schemes=("scheme_id", "count"), words=("word_count", "sum"))
                .sort_values("schemes", ascending=True)
            )
            fig_cat = px.bar(
                cat_counts,
                x="schemes",
                y="category",
                orientation="h",
                text="schemes",
                title="Schemes by Policy Category",
                labels={"schemes": "Number of Schemes", "category": "Policy Category"},
                color_discrete_sequence=[PALETTE["navy"]],
            )
            fig_cat.update_traces(
                texttemplate="%{text} scheme(s)",
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=PALETTE["text"], size=11),
            )
            fig_cat.update_xaxes(
                title_text="Number of Schemes",
                dtick=1,
                range=[0, max(float(cat_counts["schemes"].max()) + 0.9, 2.5)],
            )
            fig_cat.update_yaxes(title_text="Policy Category")
            st.plotly_chart(apply_plotly_theme(fig_cat, height=350), width="stretch")

        with col_right:
            matrix_df = df[["short_name", "has_age_rule", "has_income_cap", "bpl_required"]].copy()
            matrix_df["Has Exclusions"] = df["exclusions_count"] > 0
            matrix_df["Age Rule"] = matrix_df["has_age_rule"].astype(int)
            matrix_df["Income Cap"] = matrix_df["has_income_cap"].astype(int)
            matrix_df["BPL Rule"] = matrix_df["bpl_required"].fillna(False).astype(int)
            matrix_df["Exclusions"] = matrix_df["Has Exclusions"].astype(int)

            z_cols = ["Age Rule", "Income Cap", "BPL Rule", "Exclusions"]
            z_vals = matrix_df[z_cols].values
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=z_vals,
                    x=z_cols,
                    y=matrix_df["short_name"],
                    colorscale=[[0, "#EEF2F6"], [1, PALETTE["teal"]]],
                    showscale=False,
                    text=[["Yes" if v == 1 else "No" for v in row] for row in z_vals],
                    texttemplate="%{text}",
                    textfont=dict(size=12),
                    hovertemplate="Scheme: %{y}<br>Criterion: %{x}<br>Present: %{text}<extra></extra>",
                )
            )
            fig_heat.update_layout(title="Eligibility Criterion Coverage by Scheme")
            fig_heat.update_xaxes(title_text="Criterion Type", side="bottom")
            fig_heat.update_yaxes(title_text="Scheme")
            st.plotly_chart(apply_plotly_theme(fig_heat, height=350), width="stretch")

        col_b1, col_b2 = st.columns(2)

        with col_b1:
            quant_df = df[df["quantifiable_annual_value_inr"].notna()].sort_values(
                "quantifiable_annual_value_inr", ascending=True
            )
            if not quant_df.empty:
                fig_ben = px.bar(
                    quant_df,
                    x="quantifiable_annual_value_inr",
                    y="short_name",
                    orientation="h",
                    text=quant_df["quantifiable_annual_value_inr"].map(lambda v: f"Rs {int(v):,}"),
                    title="Documented Monetary Benefit / Cover (INR)",
                    labels={
                        "quantifiable_annual_value_inr": "Documented Value (INR)",
                        "short_name": "Scheme",
                        "category": "Category",
                    },
                    color="category",
                    color_discrete_sequence=[PALETTE["teal"], PALETTE["slate"], PALETTE["navy"], "#4A7C59"],
                )
                fig_ben.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=PALETTE["text"], size=11),
                )
                fig_ben.update_xaxes(
                    title_text="Documented Annual / Grant Amount (INR)",
                    range=[0, float(quant_df["quantifiable_annual_value_inr"].max()) * 1.28],
                )
                fig_ben.update_yaxes(title_text="Scheme")
                st.plotly_chart(apply_plotly_theme(fig_ben, height=370), width="stretch")
                st.caption(
                    "Only schemes with fixed INR figures in the source files are plotted (SSY rate-based and NSP variable scholarships are excluded)."
                )

        with col_b2:
            doc_df = df.sort_values("documents_count", ascending=True)
            fig_docs = go.Figure()
            fig_docs.add_trace(
                go.Bar(
                    name="Required Documents",
                    y=doc_df["short_name"],
                    x=doc_df["documents_count"],
                    orientation="h",
                    text=doc_df["documents_count"],
                    textposition="outside",
                    textfont=dict(color=PALETTE["text"], size=11),
                    marker_color=PALETTE["slate"],
                )
            )
            fig_docs.add_trace(
                go.Bar(
                    name="Application Steps",
                    y=doc_df["short_name"],
                    x=doc_df["steps_count"],
                    orientation="h",
                    text=doc_df["steps_count"],
                    textposition="outside",
                    textfont=dict(color=PALETTE["text"], size=11),
                    marker_color=PALETTE["teal"],
                )
            )
            fig_docs.update_layout(
                barmode="group",
                title="Application Complexity: Required Documents vs Steps",
            )
            max_cnt = max(int(doc_df["documents_count"].max()), int(doc_df["steps_count"].max()), 1)
            fig_docs.update_xaxes(title_text="Count", dtick=1, range=[0, max_cnt + 1.5])
            fig_docs.update_yaxes(title_text="Scheme")
            st.plotly_chart(apply_plotly_theme(fig_docs, height=370), width="stretch")
