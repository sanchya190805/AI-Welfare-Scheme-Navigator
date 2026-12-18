"""Explainable Deterministic Eligibility Analyzer page."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.eligibility import SCHEME_RELEVANT_FIELDS, EligibilityResult, evaluate_all_schemes, evaluate_scheme
from src.scheme_catalog import SCHEME_REGISTRY, get_scheme_by_id
from src.ui.theme import render_page_header, status_badge_html

TRI_OPTIONS = ["Not provided", "Yes", "No"]

SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "Custom input": {},
    "Example: 65-yr BPL Widow in Punjab (Eligible for IGNWPS, IGNOAPS)": {
        "age": 65,
        "gender": "Female",
        "marital_status": "Widow",
        "state": "Punjab",
        "is_bpl": True,
        "secc_or_state_covered": True,
        "is_indian_resident": True,
        "residence_area": "Rural",
        "rural_kutcha_or_houseless": True,
        "awaas_plus_listed": True,
    },
    "Example: 72-yr Senior Citizen (Eligible for Ayushman Vay Vandana 70+)": {
        "age": 72,
        "gender": "Male",
        "marital_status": "Married",
        "state": "Haryana",
        "annual_income": 800_000,
        "is_bpl": False,
        "secc_or_state_covered": False,
        "is_indian_resident": True,
    },
    "Example: Incomplete Urban Housing Profile (Potentially Eligible)": {
        "age": 38,
        "gender": "Female",
        "state": "Maharashtra",
        "residence_area": "Urban",
        "annual_income": 280_000,
        "owns_pucca_house": None,
    },
    "Example: Farmer with Excluded Profession (Not Eligible for PM-KISAN)": {
        "age": 45,
        "gender": "Male",
        "state": "Uttar Pradesh",
        "owns_cultivable_land": True,
        "is_institutional_landholder": False,
        "has_exclusion_category": True,
    },
}


def _tri_to_bool(choice: str) -> bool | None:
    if choice == "Yes":
        return True
    if choice == "No":
        return False
    return None


def _bool_to_tri_index(val: bool | None) -> int:
    if val is True:
        return 1
    if val is False:
        return 2
    return 0


def _build_markdown_report(results: list[EligibilityResult]) -> str:
    """Create a downloadable Markdown summary report from deterministic results."""
    lines = ["# AI Welfare Scheme Navigator — Eligibility Report", ""]
    for res in results:
        scheme = get_scheme_by_id(res.scheme_id)
        lines.append(f"## {res.scheme_name}")
        lines.append(f"- **Status:** {res.status}")
        lines.append(f"- **Summary:** {res.explanation}")
        lines.append(f"- **Source:** `data/{res.source_file}`")
        if scheme and scheme.official_sources:
            lines.append(f"- **Official Portal:** {', '.join(scheme.official_sources)}")
        lines.append("")
        lines.append("| Eligibility Criterion | User Profile | Scheme Requirement | Result |")
        lines.append("|---|---|---|---|")
        for row in res.criteria_table_rows:
            lines.append(
                f"| {row['Eligibility Criterion']} | {row['User Profile']} | "
                f"{row['Scheme Requirement']} | {row['Result']} |"
            )
        if scheme and scheme.documents_required and res.status != "Not Eligible":
            lines.append("")
            lines.append("**Documents Required:** " + ", ".join(scheme.documents_required))
        lines.append("")
    return "\n".join(lines)


def _render_document_readiness(results: list[EligibilityResult], key_prefix: str) -> None:
    """Interactive document readiness checklist for Eligible / Potentially Eligible schemes."""
    actionable = [r for r in results if r.status != "Not Eligible"]
    if not actionable:
        return

    all_docs: list[str] = []
    doc_to_schemes: dict[str, list[str]] = {}
    for res in actionable:
        scheme = get_scheme_by_id(res.scheme_id)
        if not scheme:
            continue
        for doc in scheme.documents_required:
            if doc not in doc_to_schemes:
                all_docs.append(doc)
                doc_to_schemes[doc] = []
            doc_to_schemes[doc].append(res.short_name)

    if not all_docs:
        return

    st.markdown("---")
    st.subheader("Document Readiness Checklist")
    st.caption("Check off documents you already have ready for your eligible / potentially eligible schemes.")

    ready_count = 0
    cols = st.columns(2)
    for idx, doc in enumerate(all_docs):
        schemes_lbl = ", ".join(doc_to_schemes[doc])
        checked = cols[idx % 2].checkbox(f"{doc} ({schemes_lbl})", key=f"{key_prefix}_doc_{idx}")
        if checked:
            ready_count += 1

    pct = ready_count / len(all_docs)
    st.progress(pct, text=f"Document readiness: {ready_count} / {len(all_docs)} documents ready ({int(pct * 100)}%)")


def _render_result_card(res: EligibilityResult, expanded: bool = True) -> None:
    st.markdown(
        f"#### {res.scheme_name} &nbsp; {status_badge_html(res.status)}",
        unsafe_allow_html=True,
    )
    st.write(res.explanation)

    m1, m2, m3 = st.columns(3)
    m1.metric("Satisfied Conditions", len(res.satisfied_conditions))
    m2.metric("Failed Conditions", len(res.failed_conditions))
    m3.metric("Missing Attributes", len(res.missing_conditions))

    with st.expander(f"Eligibility Criteria Breakdown — {res.short_name}", expanded=expanded):
        df_rows = pd.DataFrame(res.criteria_table_rows)
        st.dataframe(df_rows, width="stretch", hide_index=True)
        if res.notes:
            for note in res.notes:
                st.info(note)
        scheme = get_scheme_by_id(res.scheme_id)
        portal = ", ".join(scheme.official_sources) if scheme else ""
        st.caption(f"Deterministic rules grounded in `data/{res.source_file}` • Portal: {portal}")


def _collect_scheme_specific_profile(scheme_id: str, preset: dict[str, Any]) -> dict[str, Any]:
    """Render ONLY input widgets relevant to the selected scheme."""
    needed = SCHEME_RELEVANT_FIELDS[scheme_id]
    profile: dict[str, Any] = {}
    cols = st.columns(2)
    col_idx = 0

    def next_col():
        nonlocal col_idx
        c = cols[col_idx % 2]
        col_idx += 1
        return c

    if "age" in needed:
        provide_age = next_col().checkbox("Provide applicant age", value=True, key=f"{scheme_id}_has_age")
        if provide_age:
            profile["age"] = next_col().number_input(
                "Applicant Age (years)", 0, 120, int(preset.get("age", 35)), key=f"{scheme_id}_age"
            )
        else:
            profile["age"] = None

    if "gender" in needed:
        genders = ["Not provided", "Female", "Male", "Other"]
        default_g = preset.get("gender", "Not provided")
        profile["gender"] = next_col().selectbox(
            "Gender", genders, index=genders.index(default_g) if default_g in genders else 0, key=f"{scheme_id}_gender"
        )

    if "marital_status" in needed:
        statuses = ["Not provided", "Widow", "Married", "Unmarried", "Divorced/Separated"]
        default_m = preset.get("marital_status", "Not provided")
        profile["marital_status"] = next_col().selectbox(
            "Marital Status",
            statuses,
            index=statuses.index(default_m) if default_m in statuses else 0,
            key=f"{scheme_id}_marital",
        )

    if "state" in needed:
        profile["state"] = next_col().text_input("State / UT", value=str(preset.get("state", "")), key=f"{scheme_id}_state")

    if "is_indian_resident" in needed:
        choice = next_col().selectbox(
            "Indian Resident?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("is_indian_resident")),
            key=f"{scheme_id}_resident",
        )
        profile["is_indian_resident"] = _tri_to_bool(choice)

    if "owns_cultivable_land" in needed:
        choice = next_col().selectbox(
            "Owns cultivable land in family name (per state land records)?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("owns_cultivable_land")),
            key=f"{scheme_id}_land",
        )
        profile["owns_cultivable_land"] = _tri_to_bool(choice)

    if "is_institutional_landholder" in needed:
        choice = next_col().selectbox(
            "Is this an institutional landholder?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("is_institutional_landholder")),
            key=f"{scheme_id}_inst",
        )
        profile["is_institutional_landholder"] = _tri_to_bool(choice)

    if "has_exclusion_category" in needed:
        choice = next_col().selectbox(
            "Any family member: tax payer, govt employee (non-Group D), pension >= Rs 10k/mo, MP/MLA, or doctor/engineer/lawyer/CA/architect?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("has_exclusion_category")),
            key=f"{scheme_id}_excl",
        )
        profile["has_exclusion_category"] = _tri_to_bool(choice)

    if "secc_or_state_covered" in needed:
        choice = next_col().selectbox(
            "Covered under SECC 2011 criteria or state PM-JAY extension?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("secc_or_state_covered")),
            key=f"{scheme_id}_secc",
        )
        profile["secc_or_state_covered"] = _tri_to_bool(choice)

    if "residence_area" in needed:
        areas = ["Not provided", "Urban", "Rural"]
        default_a = preset.get("residence_area", "Not provided")
        area = next_col().selectbox(
            "Residence Area", areas, index=areas.index(default_a) if default_a in areas else 0, key=f"{scheme_id}_area"
        )
        profile["residence_area"] = area

        if area == "Urban":
            pucca_choice = next_col().selectbox(
                "Does family own a pucca house anywhere in India?",
                TRI_OPTIONS,
                index=_bool_to_tri_index(preset.get("owns_pucca_house")),
                key=f"{scheme_id}_pucca",
            )
            profile["owns_pucca_house"] = _tri_to_bool(pucca_choice)
        elif area == "Rural":
            kutcha_choice = next_col().selectbox(
                "Houseless or living in a kutcha house?",
                TRI_OPTIONS,
                index=_bool_to_tri_index(preset.get("rural_kutcha_or_houseless")),
                key=f"{scheme_id}_kutcha",
            )
            profile["rural_kutcha_or_houseless"] = _tri_to_bool(kutcha_choice)
            awaas_choice = next_col().selectbox(
                "Included in SECC / Awaas+ survey list?",
                TRI_OPTIONS,
                index=_bool_to_tri_index(preset.get("awaas_plus_listed")),
                key=f"{scheme_id}_awaas",
            )
            profile["awaas_plus_listed"] = _tri_to_bool(awaas_choice)

    if "annual_income" in needed and (scheme_id != "pm_awas_yojana" or profile.get("residence_area") == "Urban"):
        has_inc = next_col().checkbox(
            "Provide annual household income",
            value=("annual_income" in preset),
            key=f"{scheme_id}_has_inc",
        )
        if has_inc:
            profile["annual_income"] = next_col().number_input(
                "Annual Household Income (Rs)",
                0,
                50_000_000,
                int(preset.get("annual_income", 200_000)),
                step=25_000,
                key=f"{scheme_id}_inc",
            )
        else:
            profile["annual_income"] = None

    if "has_girl_child" in needed:
        girl_choice = next_col().selectbox(
            "Applying for a girl child?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("has_girl_child")),
            key=f"{scheme_id}_girl",
        )
        profile["has_girl_child"] = _tri_to_bool(girl_choice)
        if profile["has_girl_child"] is True:
            has_gage = next_col().checkbox("Provide girl child age", value=True, key=f"{scheme_id}_has_gage")
            profile["girl_child_age"] = (
                next_col().number_input("Girl Child Age (years)", 0, 25, int(preset.get("girl_child_age", 5)), key=f"{scheme_id}_gage")
                if has_gage
                else None
            )
            has_accts = next_col().checkbox("Provide existing family SSY accounts count", value=True, key=f"{scheme_id}_has_accts")
            profile["existing_ssy_accounts"] = (
                next_col().number_input("Existing SSY accounts in family", 0, 5, int(preset.get("existing_ssy_accounts", 0)), key=f"{scheme_id}_accts")
                if has_accts
                else None
            )
            profile["second_birth_twins_triplets"] = next_col().checkbox(
                "Twins/triplets in second birth?",
                value=bool(preset.get("second_birth_twins_triplets", False)),
                key=f"{scheme_id}_twins",
            )

    if "is_enrolled_student" in needed:
        enr_choice = next_col().selectbox(
            "Enrolled in a recognised institution (Class 1 to PhD)?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("is_enrolled_student")),
            key=f"{scheme_id}_enrolled",
        )
        profile["is_enrolled_student"] = _tri_to_bool(enr_choice)

    if "category" in needed:
        cats = ["Not provided", "SC", "ST", "OBC", "Minority", "General", "EWS"]
        default_c = preset.get("category", "Not provided")
        profile["category"] = next_col().selectbox(
            "Social Category",
            cats,
            index=cats.index(default_c) if default_c in cats else 0,
            key=f"{scheme_id}_cat",
        )

    if "class12_above_80_percentile" in needed:
        p80_choice = next_col().selectbox(
            "Scored above 80th percentile in Class 12? (for Central Sector Scheme)",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("class12_above_80_percentile")),
            key=f"{scheme_id}_p80",
        )
        profile["class12_above_80_percentile"] = _tri_to_bool(p80_choice)

    if "is_bpl" in needed:
        bpl_choice = next_col().selectbox(
            "Belongs to a Below Poverty Line (BPL) household?",
            TRI_OPTIONS,
            index=_bool_to_tri_index(preset.get("is_bpl")),
            key=f"{scheme_id}_bpl",
        )
        profile["is_bpl"] = _tri_to_bool(bpl_choice)

    return profile


def render_eligibility_page() -> None:
    """Render the Deterministic Eligibility Analysis Engine page."""
    render_page_header(
        kicker="Explainable Rule Engine",
        title="Deterministic Eligibility Analyzer",
        subtitle=(
            "Rule-based eligibility decisions grounded strictly in official scheme criteria. "
            "Missing attributes yield 'Potentially Eligible — additional information required' rather than false rejections."
        ),
    )

    pre_id = st.session_state.pop("preselected_scheme_id", None)

    sample_choice = st.selectbox(
        "Load a labelled example profile (optional)",
        list(SAMPLE_PROFILES.keys()),
        help="Clearly labelled sample profiles to demonstrate Eligible, Potentially Eligible, and Not Eligible outcomes.",
    )
    preset = SAMPLE_PROFILES[sample_choice]

    mode_tab1, mode_tab2 = st.tabs(["Single-Scheme Targeted Check", "All-Schemes Profile Scan"])

    with mode_tab1:
        scheme_names = [s.name for s in SCHEME_REGISTRY]
        default_idx = 0
        if pre_id:
            for idx, s in enumerate(SCHEME_REGISTRY):
                if s.scheme_id == pre_id:
                    default_idx = idx
                    break
        scheme_name = st.selectbox("Select target scheme", scheme_names, index=default_idx)
        target_scheme = next(s for s in SCHEME_REGISTRY if s.name == scheme_name)
        st.caption(
            f"Showing only attributes relevant to **{target_scheme.short_name}** ({len(SCHEME_RELEVANT_FIELDS[target_scheme.scheme_id])} attributes)."
        )
        profile = _collect_scheme_specific_profile(target_scheme.scheme_id, preset)
        if st.button("Evaluate Scheme Eligibility", type="primary", key="eval_single"):
            st.session_state["single_eval_result"] = evaluate_scheme(target_scheme.scheme_id, profile)

        single_res: EligibilityResult | None = st.session_state.get("single_eval_result")
        if single_res is not None and single_res.scheme_id == target_scheme.scheme_id:
            st.markdown("---")
            _render_result_card(single_res, expanded=True)
            _render_document_readiness([single_res], key_prefix=f"single_{single_res.scheme_id}")
            st.download_button(
                "Download Eligibility Report (.md)",
                data=_build_markdown_report([single_res]).encode("utf-8"),
                file_name=f"eligibility_{single_res.scheme_id}.md",
                mime="text/markdown",
            )

    with mode_tab2:
        st.caption("Complete applicable household attributes. Leave unknown fields as 'Not provided'.")
        with st.form("all_schemes_form"):
            c1, c2, c3 = st.columns(3)
            age_provided = c1.checkbox("Include Age", value=True)
            age_val = c1.number_input("Age (years)", 0, 120, int(preset.get("age", 35))) if age_provided else None
            gender = c2.selectbox(
                "Gender",
                ["Not provided", "Female", "Male", "Other"],
                index=["Not provided", "Female", "Male", "Other"].index(preset.get("gender", "Not provided")),
            )
            marital = c3.selectbox(
                "Marital Status",
                ["Not provided", "Widow", "Married", "Unmarried"],
                index=["Not provided", "Widow", "Married", "Unmarried"].index(preset.get("marital_status", "Not provided")),
            )

            state = c1.text_input("State / UT", value=str(preset.get("state", "")))
            category = c2.selectbox(
                "Category",
                ["Not provided", "SC", "ST", "OBC", "Minority", "General", "EWS"],
                index=["Not provided", "SC", "ST", "OBC", "Minority", "General", "EWS"].index(
                    preset.get("category", "Not provided")
                ),
            )
            inc_provided = c3.checkbox("Include Annual Income", value=("annual_income" in preset))
            annual_income = (
                c3.number_input(
                    "Annual Household Income (Rs)",
                    0,
                    50_000_000,
                    int(preset.get("annual_income", 200_000)),
                    step=25_000,
                )
                if inc_provided
                else None
            )

            c4, c5, c6 = st.columns(3)
            is_indian = _tri_to_bool(
                c4.selectbox("Indian Resident?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("is_indian_resident", True)))
            )
            is_bpl = _tri_to_bool(
                c5.selectbox("BPL Household?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("is_bpl")))
            )
            secc = _tri_to_bool(
                c6.selectbox(
                    "SECC 2011 / PM-JAY State Cover?",
                    TRI_OPTIONS,
                    index=_bool_to_tri_index(preset.get("secc_or_state_covered")),
                )
            )

            area = c4.selectbox(
                "Residence Area",
                ["Not provided", "Urban", "Rural"],
                index=["Not provided", "Urban", "Rural"].index(preset.get("residence_area", "Not provided")),
            )
            owns_pucca = _tri_to_bool(
                c5.selectbox(
                    "Owns Pucca House (Urban)?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("owns_pucca_house"))
                )
            )
            kutcha = _tri_to_bool(
                c6.selectbox(
                    "Rural Kutcha / Houseless?",
                    TRI_OPTIONS,
                    index=_bool_to_tri_index(preset.get("rural_kutcha_or_houseless")),
                )
            )
            awaas = _tri_to_bool(
                c4.selectbox(
                    "Listed in SECC / Awaas+ (Rural)?",
                    TRI_OPTIONS,
                    index=_bool_to_tri_index(preset.get("awaas_plus_listed")),
                )
            )

            owns_land = _tri_to_bool(
                c5.selectbox(
                    "Owns Cultivable Land?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("owns_cultivable_land"))
                )
            )
            inst_land = _tri_to_bool(
                c6.selectbox(
                    "Institutional Landholder?",
                    TRI_OPTIONS,
                    index=_bool_to_tri_index(preset.get("is_institutional_landholder")),
                )
            )
            excl_cat = _tri_to_bool(
                c4.selectbox(
                    "PM-KISAN Exclusion Applies?",
                    TRI_OPTIONS,
                    index=_bool_to_tri_index(preset.get("has_exclusion_category")),
                )
            )
            enrolled = _tri_to_bool(
                c5.selectbox(
                    "Enrolled Student?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("is_enrolled_student"))
                )
            )
            has_girl = _tri_to_bool(
                c6.selectbox(
                    "Has Girl Child (< 10 yrs)?", TRI_OPTIONS, index=_bool_to_tri_index(preset.get("has_girl_child"))
                )
            )

            submitted = st.form_submit_button("Run All-Scheme Deterministic Scan", type="primary")

        if submitted:
            full_profile = {
                "age": age_val,
                "gender": gender,
                "marital_status": marital,
                "state": state,
                "category": category,
                "annual_income": annual_income,
                "is_indian_resident": is_indian,
                "is_bpl": is_bpl,
                "secc_or_state_covered": secc,
                "residence_area": area,
                "owns_pucca_house": owns_pucca,
                "rural_kutcha_or_houseless": kutcha,
                "awaas_plus_listed": awaas,
                "owns_cultivable_land": owns_land,
                "is_institutional_landholder": inst_land,
                "has_exclusion_category": excl_cat,
                "is_enrolled_student": enrolled,
                "has_girl_child": has_girl,
                "girl_child_age": 6 if has_girl is True else None,
                "existing_ssy_accounts": 0 if has_girl is True else None,
            }
            st.session_state["all_eval_results"] = evaluate_all_schemes(full_profile)

        results: list[EligibilityResult] | None = st.session_state.get("all_eval_results")
        if results is not None:
            st.markdown("---")
            el_cnt = sum(1 for r in results if r.status == "Eligible")
            pot_cnt = sum(1 for r in results if r.status.startswith("Potentially"))
            no_cnt = sum(1 for r in results if r.status == "Not Eligible")
            s1, s2, s3 = st.columns(3)
            s1.metric("Eligible", el_cnt)
            s2.metric("Potentially Eligible (Needs Info)", pot_cnt)
            s3.metric("Not Eligible", no_cnt)

            for r in results:
                st.markdown("---")
                _render_result_card(r, expanded=(r.status != "Not Eligible"))

            _render_document_readiness(results, key_prefix="all_scan")
            st.download_button(
                "Download Full Eligibility Report (.md)",
                data=_build_markdown_report(results).encode("utf-8"),
                file_name="welfare_eligibility_report.md",
                mime="text/markdown",
            )
