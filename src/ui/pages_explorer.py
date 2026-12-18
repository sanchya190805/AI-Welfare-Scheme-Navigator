"""Data-driven Scheme Explorer and side-by-side comparison module."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.scheme_catalog import SchemeMetadata, load_dynamic_schemes
from src.ui.theme import render_page_header


def _matches_filters(
    scheme: SchemeMetadata,
    keyword: str,
    selected_categories: list[str],
    selected_groups: list[str],
    age_filter: str,
    income_filter: str,
) -> bool:
    if selected_categories and scheme.category not in selected_categories:
        return False
    if selected_groups and scheme.beneficiary_group not in selected_groups:
        return False

    if age_filter == "Has explicit age rule" and scheme.age_min is None and scheme.age_max is None:
        return False
    if age_filter == "Senior citizens (60+ / 70+)" and (scheme.age_min is None or scheme.age_min < 60):
        return False
    if age_filter == "Girl child (< 10 yrs)" and scheme.scheme_id != "sukanya_samriddhi":
        return False
    if age_filter == "No age restriction" and (scheme.age_min is not None or scheme.age_max is not None):
        return False

    if income_filter == "Explicit income cap" and scheme.income_limit_inr is None:
        return False
    if income_filter == "BPL required" and scheme.bpl_required is not True:
        return False
    if income_filter == "No fixed income cap" and (scheme.income_limit_inr is not None or scheme.bpl_required is True):
        return False

    if keyword.strip():
        needle = keyword.strip().lower()
        haystack = " ".join(
            [
                scheme.name,
                scheme.short_name,
                scheme.category,
                scheme.overview,
                scheme.eligibility_summary,
                scheme.benefits_summary,
                " ".join(scheme.keywords),
            ]
        ).lower()
        if needle not in haystack:
            return False
    return True


def _render_scheme_detail(scheme: SchemeMetadata, on_navigate: callable) -> None:
    top_l, top_r = st.columns([3.2, 1.2])
    with top_l:
        st.markdown(f"### {scheme.name}")
        st.caption(
            f"Category: {scheme.category} | Governance: {scheme.implementing_level} | "
            f"Source File: `{scheme.source_file}`"
        )
    with top_r:
        if st.button("Check Eligibility for This Scheme", type="primary", width="stretch"):
            on_navigate("Eligibility Analyzer", scheme_id=scheme.scheme_id)

    m1, m2, m3 = st.columns(3)
    m1.metric("Age Rule", scheme.age_rule_note.split(".")[0][:45])
    m2.metric(
        "BPL Requirement",
        "Required (central)"
        if scheme.bpl_required
        else ("Scheme/SECC dependent" if scheme.bpl_required is None else "Not required"),
    )
    m3.metric("Required Documents", len(scheme.documents_required))

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Overview**")
        st.write(scheme.overview)
        st.markdown("**Objective**")
        st.write(scheme.objective)
        st.markdown("**Target Beneficiaries**")
        st.write(scheme.target_beneficiaries)
        st.markdown("**Eligibility Requirements**")
        st.write(scheme.eligibility_summary)
        st.markdown("**Age & Income Criteria**")
        st.markdown(f"- **Age:** {scheme.age_rule_note}")
        st.markdown(f"- **Income / BPL:** {scheme.income_rule_note}")

    with c_right:
        st.markdown("**Benefits**")
        st.info(scheme.benefits_summary)
        st.markdown("**Required Documents**")
        if scheme.documents_required:
            for doc in scheme.documents_required:
                st.markdown(f"- {doc}")
        else:
            st.caption("Not specified in source summary.")
        st.markdown("**Application Procedure**")
        if scheme.application_process:
            for idx, step in enumerate(scheme.application_process, start=1):
                st.markdown(f"{idx}. {step}")
        else:
            st.caption("Not specified in source summary.")

    st.markdown("**Exclusions & Important Conditions**")
    if scheme.exclusions:
        for ex in scheme.exclusions:
            st.markdown(f"- Exclusion: {ex}")
    else:
        st.markdown("- Exclusions: None separately listed in source summary beyond core eligibility rules.")

    for cond in scheme.important_conditions:
        st.markdown(f"- Condition: {cond}")

    st.markdown("**Official Source & Reference**")
    for url in scheme.official_sources:
        st.markdown(f"- {url} (indexed from `data/{scheme.source_file}`)")


def render_explorer_page(diagnostics: dict, on_navigate: callable) -> None:
    """Render the interactive Scheme Explorer and comparison view."""
    render_page_header(
        kicker="Scheme Discovery & Reference",
        title="Data-Driven Scheme Explorer",
        subtitle="Filter schemes by policy attributes, inspect structured eligibility rules, and compare schemes side by side.",
    )

    schemes = load_dynamic_schemes()
    categories = sorted({s.category for s in schemes})
    groups = sorted({s.beneficiary_group for s in schemes})

    pre_id = st.session_state.pop("preselected_scheme_id", None)

    with st.expander("Search & Filter Controls", expanded=True):
        f1, f2, f3 = st.columns([2, 1.5, 1.5])
        keyword = f1.text_input("Search by scheme name or keyword", placeholder="e.g., pension, SECC, 80C, farmer, EWS")
        selected_cats = f2.multiselect("Category", categories)
        selected_groups = f3.multiselect("Beneficiary Group", groups)

        f4, f5 = st.columns(2)
        age_filter = f4.selectbox(
            "Age Criteria Filter",
            ["All", "Has explicit age rule", "Senior citizens (60+ / 70+)", "Girl child (< 10 yrs)", "No age restriction"],
        )
        income_filter = f5.selectbox(
            "Income / BPL Criteria Filter",
            ["All", "Explicit income cap", "BPL required", "No fixed income cap"],
        )

    filtered = [
        s
        for s in schemes
        if _matches_filters(s, keyword, selected_cats, selected_groups, age_filter, income_filter)
    ]

    st.caption(f"Showing {len(filtered)} of {len(schemes)} schemes (parsed live from `data/`).")
    if not filtered:
        st.info("No schemes match the active filters. Reset one or more filter controls.")
        return

    tab_detail, tab_compare = st.tabs(["Structured Scheme Detail", "Side-by-Side Comparison"])

    with tab_detail:
        names = [s.name for s in filtered]
        default_idx = 0
        if pre_id:
            for i, s in enumerate(filtered):
                if s.scheme_id == pre_id:
                    default_idx = i
                    break
        selected_name = st.selectbox("Select a scheme to inspect", names, index=default_idx)
        selected_scheme = next(s for s in filtered if s.name == selected_name)
        st.markdown("---")
        _render_scheme_detail(selected_scheme, on_navigate=on_navigate)

    with tab_compare:
        id_map = {s.scheme_id: s for s in schemes}
        default_ids = [s.scheme_id for s in filtered[:3]]
        chosen_names = st.multiselect(
            "Select 2 to 4 schemes to compare",
            [s.short_name for s in schemes],
            default=[id_map[sid].short_name for sid in default_ids if sid in id_map],
            max_selections=4,
        )
        if len(chosen_names) < 2:
            st.info("Select at least 2 schemes to view a side-by-side comparison.")
        else:
            chosen = [s for s in schemes if s.short_name in chosen_names]
            rows = []
            fields = [
                ("Category", lambda s: s.category),
                ("Target Beneficiaries", lambda s: s.target_beneficiaries),
                ("Governance Level", lambda s: s.implementing_level),
                ("Age Rule", lambda s: s.age_rule_note),
                ("Income / BPL Rule", lambda s: s.income_rule_note),
                ("Gender Scope", lambda s: s.gender_specific),
                ("Benefits", lambda s: s.benefits_summary),
                ("Required Documents", lambda s: ", ".join(s.documents_required)),
                ("Official Portal", lambda s: ", ".join(s.official_sources)),
            ]
            for label, getter in fields:
                row = {"Attribute": label}
                for s in chosen:
                    row[s.short_name] = getter(s)
                rows.append(row)
            compare_df = pd.DataFrame(rows)
            st.dataframe(compare_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Comparison CSV",
                data=compare_df.to_csv(index=False).encode("utf-8"),
                file_name="welfare_scheme_comparison.csv",
                mime="text/csv",
            )
