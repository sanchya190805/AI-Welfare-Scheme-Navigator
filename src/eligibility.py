"""Deterministic, explainable, rule-based eligibility analysis engine.

All eligibility rules and thresholds are derived strictly from the seven official
scheme summary documents in data/. Missing user attributes never trigger false
rejections and instead classify as 'Potentially Eligible — additional information required'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from src.scheme_catalog import ID_TO_SCHEME, SCHEME_REGISTRY

EligibilityStatus = Literal[
    "Eligible",
    "Potentially Eligible — additional information required",
    "Not Eligible",
]

CriterionOutcome = Literal["Satisfied", "Failed", "Missing Info", "Informational"]

# Attributes relevant to each scheme so UI only asks scheme-specific questions
SCHEME_RELEVANT_FIELDS: dict[str, list[str]] = {
    "pm_kisan": [
        "owns_cultivable_land",
        "is_institutional_landholder",
        "has_exclusion_category",
    ],
    "ayushman_bharat": [
        "age",
        "secc_or_state_covered",
    ],
    "pm_awas_yojana": [
        "residence_area",
        "owns_pucca_house",
        "annual_income",
        "rural_kutcha_or_houseless",
        "awaas_plus_listed",
    ],
    "sukanya_samriddhi": [
        "is_indian_resident",
        "has_girl_child",
        "girl_child_age",
        "existing_ssy_accounts",
        "second_birth_twins_triplets",
    ],
    "national_scholarship": [
        "is_indian_resident",
        "is_enrolled_student",
        "category",
        "annual_income",
        "class12_above_80_percentile",
        "state",
    ],
    "widow_pension": [
        "age",
        "gender",
        "marital_status",
        "is_bpl",
        "state",
    ],
    "old_age_pension": [
        "age",
        "is_bpl",
        "state",
    ],
}


@dataclass
class CriterionCheck:
    """Single row in the explainable eligibility breakdown table."""

    criterion: str
    user_profile: str
    scheme_requirement: str
    result: CriterionOutcome
    detail: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "Eligibility Criterion": self.criterion,
            "User Profile": self.user_profile,
            "Scheme Requirement": self.scheme_requirement,
            "Result": self.result,
        }


@dataclass
class EligibilityResult:
    """Complete deterministic assessment for one scheme."""

    scheme_id: str
    scheme_name: str
    short_name: str
    status: EligibilityStatus
    satisfied_conditions: list[str] = field(default_factory=list)
    failed_conditions: list[str] = field(default_factory=list)
    missing_conditions: list[str] = field(default_factory=list)
    criteria_checks: list[CriterionCheck] = field(default_factory=list)
    explanation: str = ""
    source_file: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def criteria_table_rows(self) -> list[dict[str, str]]:
        return [c.to_dict() for c in self.criteria_checks]


def _tri_bool_label(val: bool | None) -> str:
    if val is True:
        return "Yes"
    if val is False:
        return "No"
    return "Not provided"


def _finalize_result(
    scheme_id: str,
    checks: list[CriterionCheck],
    notes: list[str] | None = None,
    override_explanation: str | None = None,
) -> EligibilityResult:
    scheme = ID_TO_SCHEME[scheme_id]
    satisfied = [c.criterion for c in checks if c.result == "Satisfied"]
    failed = [c.criterion for c in checks if c.result == "Failed"]
    missing = [c.criterion for c in checks if c.result == "Missing Info"]

    if failed:
        status: EligibilityStatus = "Not Eligible"
    elif missing:
        status = "Potentially Eligible — additional information required"
    else:
        status = "Eligible"

    if override_explanation:
        explanation = override_explanation
    elif status == "Eligible":
        explanation = (
            f"All evaluated eligibility requirements for {scheme.short_name} are satisfied "
            f"based on {scheme.source_file}."
        )
    elif status == "Not Eligible":
        explanation = (
            f"Profile does not meet {len(failed)} required criterion/criteria for {scheme.short_name}: "
            + "; ".join(failed)
            + "."
        )
    else:
        explanation = (
            f"No disqualifying criteria failed for {scheme.short_name}, but {len(missing)} required "
            f"attribute(s) are missing to make a definitive determination: "
            + "; ".join(missing)
            + "."
        )

    return EligibilityResult(
        scheme_id=scheme_id,
        scheme_name=scheme.name,
        short_name=scheme.short_name,
        status=status,
        satisfied_conditions=satisfied,
        failed_conditions=failed,
        missing_conditions=missing,
        criteria_checks=checks,
        explanation=explanation,
        source_file=scheme.source_file,
        notes=notes or [],
    )


def evaluate_pm_kisan(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate PM-KISAN rules from data/pm_kisan.txt."""
    checks: list[CriterionCheck] = []
    owns_land = profile.get("owns_cultivable_land")
    is_inst = profile.get("is_institutional_landholder")
    has_excl = profile.get("has_exclusion_category")

    if owns_land is True:
        checks.append(
            CriterionCheck(
                "Cultivable land ownership",
                "Yes",
                "Landholding farmer family with cultivable land in their names",
                "Satisfied",
            )
        )
    elif owns_land is False:
        checks.append(
            CriterionCheck(
                "Cultivable land ownership",
                "No",
                "Landholding farmer family with cultivable land in their names",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "Cultivable land ownership",
                "Not provided",
                "Landholding farmer family with cultivable land in their names",
                "Missing Info",
            )
        )

    if is_inst is False:
        checks.append(
            CriterionCheck(
                "Non-institutional landholder",
                "Individual / family (non-institutional)",
                "Institutional landholders are excluded",
                "Satisfied",
            )
        )
    elif is_inst is True:
        checks.append(
            CriterionCheck(
                "Non-institutional landholder",
                "Institutional landholder",
                "Institutional landholders are excluded",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "Non-institutional landholder",
                "Not provided",
                "Must not be an institutional landholder",
                "Missing Info",
            )
        )

    if has_excl is False:
        checks.append(
            CriterionCheck(
                "PM-KISAN exclusion check",
                "No excluded member in family",
                "No govt employee (except Group D/MTS), MP/MLA/minister, pensioner >= Rs 10,000/mo, income tax payer, or registered professional",
                "Satisfied",
            )
        )
    elif has_excl is True:
        checks.append(
            CriterionCheck(
                "PM-KISAN exclusion check",
                "Matches an exclusion category",
                "Must not fall under institutional, tax-payer, govt service, high-pension, or professional exclusions",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "PM-KISAN exclusion check",
                "Not provided",
                "Confirm absence of income-tax, govt-employee, pension >= Rs 10,000/mo, or professional exclusions",
                "Missing Info",
            )
        )

    return _finalize_result("pm_kisan", checks)


def evaluate_ayushman_bharat(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate Ayushman Bharat PM-JAY rules from data/ayushman_bharat.txt."""
    checks: list[CriterionCheck] = []
    age = profile.get("age")
    secc = profile.get("secc_or_state_covered")
    notes: list[str] = []

    if age is not None and age >= 70:
        checks.append(
            CriterionCheck(
                "Senior citizen (70+) universal cover",
                f"Age {age}",
                "All senior citizens aged 70+ eligible irrespective of income (Ayushman Vay Vandana)",
                "Satisfied",
            )
        )
        checks.append(
            CriterionCheck(
                "SECC 2011 / state extension status",
                _tri_bool_label(secc),
                "Not required for citizens aged 70+",
                "Informational",
            )
        )
        return _finalize_result(
            "ayushman_bharat",
            checks,
            notes=["Eligible via 2024 Ayushman Vay Vandana provision for citizens aged 70+."],
            override_explanation=(
                "Eligible under the Ayushman Vay Vandana provision: since 2024, all senior citizens "
                "aged 70 years and above are eligible irrespective of income."
            ),
        )

    age_str = f"Age {age}" if age is not None else "Not provided"
    checks.append(
        CriterionCheck(
            "Senior citizen (70+) route",
            age_str,
            "Age >= 70 qualifies automatically; otherwise SECC 2011 / state extension applies",
            "Informational",
        )
    )

    if secc is True:
        checks.append(
            CriterionCheck(
                "SECC 2011 / state extension coverage",
                "Covered under SECC 2011 / state extension",
                "Poor/vulnerable family identified via SECC 2011 criteria or state extensions",
                "Satisfied",
            )
        )
    elif secc is False:
        checks.append(
            CriterionCheck(
                "SECC 2011 / state extension coverage",
                "Not covered",
                "Must be covered under SECC 2011 criteria or state extensions (if under age 70)",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "SECC 2011 / state extension coverage",
                "Not provided",
                "Verify household inclusion under SECC 2011 or state extensions on beneficiary.nha.gov.in",
                "Missing Info",
            )
        )

    return _finalize_result("ayushman_bharat", checks, notes=notes)


def evaluate_pm_awas_yojana(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate PMAY-Urban and PMAY-Gramin rules from data/pm_awas_yojana.txt."""
    checks: list[CriterionCheck] = []
    area = profile.get("residence_area")
    owns_pucca = profile.get("owns_pucca_house")
    income = profile.get("annual_income")
    kutcha = profile.get("rural_kutcha_or_houseless")
    awaas_plus = profile.get("awaas_plus_listed")
    notes: list[str] = []

    if not area or area == "Not provided":
        checks.append(
            CriterionCheck(
                "Residence area (Urban vs Rural)",
                "Not provided",
                "Urban (PMAY-Urban) or Rural (PMAY-Gramin) determines applicable criteria",
                "Missing Info",
            )
        )
        return _finalize_result("pm_awas_yojana", checks)

    if area == "Urban":
        checks.append(
            CriterionCheck(
                "PMAY sub-scheme track",
                "Urban",
                "Evaluated under PMAY-Urban 2.0 criteria",
                "Informational",
            )
        )
        if owns_pucca is False:
            checks.append(
                CriterionCheck(
                    "No pucca house ownership",
                    "Does not own a pucca house",
                    "Family (husband, wife, unmarried children) must not own a pucca house anywhere in India",
                    "Satisfied",
                )
            )
        elif owns_pucca is True:
            checks.append(
                CriterionCheck(
                    "No pucca house ownership",
                    "Owns a pucca house",
                    "Family must not own a pucca house anywhere in India",
                    "Failed",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "No pucca house ownership",
                    "Not provided",
                    "Family must not own a pucca house anywhere in India",
                    "Missing Info",
                )
            )

        if income is not None:
            if income <= 300_000:
                tier = "EWS (<= Rs 3 lakh)"
                inc_result: CriterionOutcome = "Satisfied"
            elif income <= 600_000:
                tier = "LIG (Rs 3–6 lakh)"
                inc_result = "Satisfied"
            elif income <= 900_000:
                tier = "MIG (Rs 6–9 lakh)"
                inc_result = "Satisfied"
            else:
                tier = "Above Rs 9 lakh MIG ceiling"
                inc_result = "Failed"
            if inc_result == "Satisfied":
                notes.append(f"Qualifies under PMAY-Urban {tier} income bracket.")
            checks.append(
                CriterionCheck(
                    "Annual family income (PMAY-Urban)",
                    f"Rs {int(income):,} ({tier})",
                    "EWS <= Rs 3L, LIG Rs 3L–6L, MIG Rs 6L–9L",
                    inc_result,
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "Annual family income (PMAY-Urban)",
                    "Not provided",
                    "Annual income up to Rs 9 lakh (EWS <= 3L, LIG 3–6L, MIG 6–9L)",
                    "Missing Info",
                )
            )
    else:
        checks.append(
            CriterionCheck(
                "PMAY sub-scheme track",
                "Rural",
                "Evaluated under PMAY-Gramin criteria",
                "Informational",
            )
        )
        if kutcha is True:
            checks.append(
                CriterionCheck(
                    "Houseless or kutcha house status",
                    "Houseless / kutcha house",
                    "Houseless rural family or living in a kutcha house",
                    "Satisfied",
                )
            )
        elif kutcha is False:
            checks.append(
                CriterionCheck(
                    "Houseless or kutcha house status",
                    "Lives in pucca house",
                    "Houseless rural family or living in a kutcha house",
                    "Failed",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "Houseless or kutcha house status",
                    "Not provided",
                    "Must be houseless or living in a kutcha house",
                    "Missing Info",
                )
            )

        if awaas_plus is True:
            checks.append(
                CriterionCheck(
                    "SECC / Awaas+ survey identification",
                    "Included in SECC / Awaas+",
                    "Identified through SECC / Awaas+ survey verified by Gram Sabha",
                    "Satisfied",
                )
            )
        elif awaas_plus is False:
            checks.append(
                CriterionCheck(
                    "SECC / Awaas+ survey identification",
                    "Not listed",
                    "Identified through SECC / Awaas+ survey verified by Gram Sabha",
                    "Failed",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "SECC / Awaas+ survey identification",
                    "Not provided",
                    "Verify inclusion in SECC / Awaas+ list with Gram Sabha",
                    "Missing Info",
                )
            )

    return _finalize_result("pm_awas_yojana", checks, notes=notes)


def evaluate_sukanya_samriddhi(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate Sukanya Samriddhi Yojana rules from data/sukanya_samriddhi.txt."""
    checks: list[CriterionCheck] = []
    resident = profile.get("is_indian_resident")
    has_girl = profile.get("has_girl_child")
    girl_age = profile.get("girl_child_age")
    existing_accts = profile.get("existing_ssy_accounts")
    twins = profile.get("second_birth_twins_triplets")

    if resident is True:
        checks.append(CriterionCheck("Indian residency", "Indian resident", "Girl child must be an Indian resident", "Satisfied"))
    elif resident is False:
        checks.append(CriterionCheck("Indian residency", "Non-resident", "Girl child must be an Indian resident", "Failed"))
    else:
        checks.append(CriterionCheck("Indian residency", "Not provided", "Girl child must be an Indian resident", "Missing Info"))

    if has_girl is False:
        checks.append(
            CriterionCheck(
                "Girl child requirement",
                "No girl child",
                "Account must be opened by parent/guardian for a girl child",
                "Failed",
            )
        )
        return _finalize_result("sukanya_samriddhi", checks)

    if has_girl is None:
        checks.append(
            CriterionCheck(
                "Girl child requirement",
                "Not provided",
                "Must be opened by parent/guardian for a girl child",
                "Missing Info",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "Girl child requirement",
                "Has girl child",
                "Account opened by parent/legal guardian for a girl child",
                "Satisfied",
            )
        )

    if girl_age is not None:
        if 0 <= girl_age < 10:
            checks.append(
                CriterionCheck(
                    "Girl child age limit",
                    f"{girl_age} years",
                    "Girl child must be below 10 years of age",
                    "Satisfied",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "Girl child age limit",
                    f"{girl_age} years",
                    "Girl child must be below 10 years of age",
                    "Failed",
                )
            )
    else:
        checks.append(
            CriterionCheck(
                "Girl child age limit",
                "Not provided",
                "Girl child must be below 10 years of age",
                "Missing Info",
            )
        )

    if existing_accts is not None:
        max_allowed = 3 if twins else 2
        if existing_accts < max_allowed:
            checks.append(
                CriterionCheck(
                    "Family account cap",
                    f"{existing_accts} existing account(s)",
                    "Max 2 accounts per family (3 if twins/triplets in 2nd birth)",
                    "Satisfied",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    "Family account cap",
                    f"{existing_accts} existing account(s)",
                    "Max 2 accounts per family (3 if twins/triplets in 2nd birth)",
                    "Failed",
                )
            )
    else:
        checks.append(
            CriterionCheck(
                "Family account cap",
                "Not provided",
                "Max 2 accounts per family (3 if twins/triplets in 2nd birth)",
                "Missing Info",
            )
        )

    return _finalize_result("sukanya_samriddhi", checks)


def evaluate_national_scholarship(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate National Scholarship Portal rules from data/national_scholarship.txt."""
    checks: list[CriterionCheck] = []
    notes: list[str] = []
    resident = profile.get("is_indian_resident")
    enrolled = profile.get("is_enrolled_student")
    income = profile.get("annual_income")
    category = profile.get("category")
    above_80 = profile.get("class12_above_80_percentile")
    state = profile.get("state")

    if resident is True:
        checks.append(CriterionCheck("Indian student status", "Indian student", "Must be an Indian student", "Satisfied"))
    elif resident is False:
        checks.append(CriterionCheck("Indian student status", "Non-Indian resident", "Must be an Indian student", "Failed"))
    else:
        checks.append(CriterionCheck("Indian student status", "Not provided", "Must be an Indian student", "Missing Info"))

    if enrolled is True:
        checks.append(
            CriterionCheck(
                "Recognised institution enrolment",
                "Enrolled",
                "Enrolled in a recognised institution (Class 1 to PhD)",
                "Satisfied",
            )
        )
    elif enrolled is False:
        checks.append(
            CriterionCheck(
                "Recognised institution enrolment",
                "Not enrolled",
                "Must be enrolled in a recognised institution",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "Recognised institution enrolment",
                "Not provided",
                "Must be enrolled in a recognised institution",
                "Missing Info",
            )
        )

    # Income / sub-scheme checks strictly grounded in national_scholarship.txt
    if income is None:
        checks.append(
            CriterionCheck(
                "Scholarship income & merit tier",
                "Annual income not provided",
                "Varies by scheme (e.g., <= Rs 2.5L for SC Post-Matric; <= Rs 4.5L + >80th percentile Class 12 for Central Sector)",
                "Missing Info",
            )
        )
    else:
        if category == "SC" and income <= 250_000:
            checks.append(
                CriterionCheck(
                    "SC Post-Matric income rule",
                    f"SC category, Rs {int(income):,}/yr",
                    "Family income up to Rs 2.5 lakh/yr for SC Post-Matric Scholarship",
                    "Satisfied",
                )
            )
        elif income <= 450_000:
            if above_80 is True:
                checks.append(
                    CriterionCheck(
                        "Central Sector Scholarship criteria",
                        f"Rs {int(income):,}/yr, >80th percentile Class 12",
                        "Above 80th percentile in Class 12 and family income <= Rs 4.5 lakh/yr",
                        "Satisfied",
                    )
                )
            elif above_80 is False:
                checks.append(
                    CriterionCheck(
                        "Scholarship scheme tier match",
                        f"Rs {int(income):,}/yr, <=80th percentile",
                        "Central Sector requires >80th percentile; other NSP schemes (SC/ST/OBC/Minority/NMMSS/Disability) depend on category/merit",
                        "Missing Info",
                    )
                )
                notes.append(
                    "Not eligible for Central Sector Scheme (>80th percentile needed), but other NSP schemes (Pre/Post-Matric, NMMSS, Disability) may still apply depending on category/class."
                )
            else:
                checks.append(
                    CriterionCheck(
                        "Central Sector / sub-scheme criteria",
                        f"Rs {int(income):,}/yr (Class 12 percentile not provided)",
                        "Income <= Rs 4.5L satisfies Central Sector cap; verify >80th percentile or category-specific NSP scheme rules",
                        "Missing Info",
                    )
                )
        else:
            checks.append(
                CriterionCheck(
                    "Documented NSP income ceilings",
                    f"Rs {int(income):,}/yr",
                    "Exceeds documented sample limits (Rs 2.5L SC Post-Matric / Rs 4.5L Central Sector); check specific NSP scheme guidelines",
                    "Failed",
                )
            )

    if state and state.strip().lower() in {"haryana", "punjab"}:
        notes.append(f"{state.strip().title()} also runs its own state post-matric scholarship portal.")

    return _finalize_result("national_scholarship", checks, notes=notes)


def evaluate_widow_pension(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate IGNWPS rules from data/widow_pension.txt."""
    checks: list[CriterionCheck] = []
    notes: list[str] = []
    gender = profile.get("gender")
    marital = profile.get("marital_status")
    age = profile.get("age")
    is_bpl = profile.get("is_bpl")
    state = profile.get("state")

    if gender in {"Male", "Other"}:
        checks.append(
            CriterionCheck(
                "Widow status (female)",
                f"Gender: {gender}",
                "Applicable to widows aged 40–79 years",
                "Failed",
            )
        )
        return _finalize_result("widow_pension", checks)

    if marital == "Widow":
        checks.append(CriterionCheck("Widow status", "Widow", "Applicant must be a widow", "Satisfied"))
    elif marital and marital != "Not provided":
        checks.append(CriterionCheck("Widow status", str(marital), "Applicant must be a widow", "Failed"))
    else:
        checks.append(CriterionCheck("Widow status", "Not provided", "Applicant must be a widow", "Missing Info"))

    if age is not None:
        if 40 <= age <= 79:
            checks.append(
                CriterionCheck(
                    "Age range (IGNWPS)",
                    f"{age} years",
                    "40 to 79 years (at 80+, moves to Old Age Pension at Rs 500/mo)",
                    "Satisfied",
                )
            )
        elif age >= 80:
            checks.append(
                CriterionCheck(
                    "Age range (IGNWPS)",
                    f"{age} years",
                    "40 to 79 years under IGNWPS (at 80+, beneficiary transitions to IGNOAPS)",
                    "Failed",
                )
            )
            notes.append("At age 80+, beneficiary moves from IGNWPS to Old Age Pension (IGNOAPS) at Rs 500/month.")
        else:
            checks.append(
                CriterionCheck(
                    "Age range (IGNWPS)",
                    f"{age} years",
                    "40 to 79 years under central IGNWPS",
                    "Failed",
                )
            )
            notes.append("State widow pension schemes may notify different age thresholds.")
    else:
        checks.append(CriterionCheck("Age range (IGNWPS)", "Not provided", "40 to 79 years", "Missing Info"))

    if is_bpl is True:
        checks.append(CriterionCheck("BPL household status", "BPL household", "Must belong to a BPL household", "Satisfied"))
    elif is_bpl is False:
        checks.append(
            CriterionCheck(
                "BPL household status",
                "Non-BPL household",
                "Central IGNWPS requires BPL household (state schemes may use their own income limits)",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "BPL household status",
                "Not provided",
                "Below Poverty Line (BPL) household required for central NSAP",
                "Missing Info",
            )
        )

    if state and state.strip().lower() in {"punjab", "haryana"}:
        notes.append(f"{state.strip().title()} adds state top-up funds with state-notified rules.")

    return _finalize_result("widow_pension", checks, notes=notes)


def evaluate_old_age_pension(profile: dict[str, Any]) -> EligibilityResult:
    """Evaluate IGNOAPS rules from data/old_age_pension.txt."""
    checks: list[CriterionCheck] = []
    notes: list[str] = []
    age = profile.get("age")
    is_bpl = profile.get("is_bpl")
    state = profile.get("state")

    if age is not None:
        if age >= 60:
            tier = "Rs 500/month (80+)" if age >= 80 else "Rs 200/month (60–79)"
            checks.append(
                CriterionCheck(
                    "Minimum age (60+)",
                    f"{age} years",
                    "Person aged 60 years or above",
                    "Satisfied",
                )
            )
            notes.append(f"Central NSAP assistance tier for age {age}: {tier} (plus applicable state top-up).")
        else:
            checks.append(
                CriterionCheck(
                    "Minimum age (60+)",
                    f"{age} years",
                    "Person aged 60 years or above",
                    "Failed",
                )
            )
    else:
        checks.append(CriterionCheck("Minimum age (60+)", "Not provided", "60 years or above", "Missing Info"))

    if is_bpl is True:
        checks.append(CriterionCheck("BPL household status", "BPL household", "Must belong to a BPL household", "Satisfied"))
    elif is_bpl is False:
        checks.append(
            CriterionCheck(
                "BPL household status",
                "Non-BPL household",
                "Central IGNOAPS requires BPL household (state schemes may notify separate income limits)",
                "Failed",
            )
        )
    else:
        checks.append(
            CriterionCheck(
                "BPL household status",
                "Not provided",
                "Below Poverty Line (BPL) household required for central NSAP",
                "Missing Info",
            )
        )

    if state and state.strip().lower() in {"punjab", "haryana"}:
        notes.append(f"{state.strip().title()} provides higher state-funded old age pension top-ups.")

    return _finalize_result("old_age_pension", checks, notes=notes)


EVALUATORS = {
    "pm_kisan": evaluate_pm_kisan,
    "ayushman_bharat": evaluate_ayushman_bharat,
    "pm_awas_yojana": evaluate_pm_awas_yojana,
    "sukanya_samriddhi": evaluate_sukanya_samriddhi,
    "national_scholarship": evaluate_national_scholarship,
    "widow_pension": evaluate_widow_pension,
    "old_age_pension": evaluate_old_age_pension,
}


def evaluate_scheme(scheme_id: str, profile: dict[str, Any]) -> EligibilityResult:
    """Run deterministic eligibility assessment for a single scheme."""
    evaluator = EVALUATORS.get(scheme_id)
    if evaluator is None:
        raise ValueError(f"Unknown scheme_id: {scheme_id}")
    return evaluator(profile)


def evaluate_all_schemes(profile: dict[str, Any]) -> list[EligibilityResult]:
    """Evaluate a profile across all 7 schemes and sort Eligible -> Potentially Eligible -> Not Eligible."""
    priority = {
        "Eligible": 0,
        "Potentially Eligible — additional information required": 1,
        "Not Eligible": 2,
    }
    results = [EVALUATORS[s.scheme_id](profile) for s in SCHEME_REGISTRY]
    results.sort(key=lambda r: (priority[r.status], len(r.failed_conditions), len(r.missing_conditions)))
    return results
