"""Dynamic scheme parser and catalog grounded directly in files inside data/."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pypdf import PdfReader

from src.config import DATA_DIR


@dataclass(frozen=True)
class SchemeMetadata:
    """Structured metadata parsed dynamically from an official scheme file in data/."""

    scheme_id: str
    name: str
    short_name: str
    source_file: str
    category: str
    beneficiary_group: str
    implementing_level: str
    overview: str
    objective: str
    target_beneficiaries: str
    eligibility_summary: str
    age_min: int | None
    age_max: int | None
    age_rule_note: str
    income_limit_inr: int | None
    income_rule_note: str
    bpl_required: bool | None
    gender_specific: str
    residence_scope: str
    benefits_summary: str
    quantifiable_benefit_label: str
    quantifiable_annual_value_inr: int | None
    exclusions: list[str]
    documents_required: list[str]
    application_process: list[str]
    important_conditions: list[str]
    official_sources: list[str]
    keywords: list[str] = field(default_factory=list)
    word_count: int = 0
    is_sample_summary: bool = False


# Domain taxonomy & deterministic rule metadata for the 7 core schemes (augmented live from disk text)
_TAXONOMY_HINTS: dict[str, dict[str, Any]] = {
    "pm_kisan.txt": {
        "scheme_id": "pm_kisan",
        "short_name": "PM-KISAN",
        "category": "Agriculture & Farmer Welfare",
        "beneficiary_group": "Landholding Farmers",
        "implementing_level": "Central (DBT)",
        "gender_specific": "All genders",
        "residence_scope": "Rural & Urban (cultivable landholders)",
        "bpl_required": False,
    },
    "ayushman_bharat.txt": {
        "scheme_id": "ayushman_bharat",
        "short_name": "Ayushman Bharat PM-JAY",
        "category": "Health Insurance",
        "beneficiary_group": "Low-Income & Senior Citizens (70+)",
        "implementing_level": "Central + State Extensions",
        "gender_specific": "All genders",
        "residence_scope": "Rural & Urban",
        "bpl_required": None,
    },
    "pm_awas_yojana.txt": {
        "scheme_id": "pm_awas_yojana",
        "short_name": "PM Awas Yojana",
        "category": "Housing",
        "beneficiary_group": "Houseless & Low/Middle-Income Families",
        "implementing_level": "Central + State / ULB / Gram Sabha",
        "gender_specific": "All genders (preference to widows, single women, transgender persons)",
        "residence_scope": "Urban (PMAY-U) & Rural (PMAY-G)",
        "bpl_required": None,
    },
    "sukanya_samriddhi.txt": {
        "scheme_id": "sukanya_samriddhi",
        "short_name": "Sukanya Samriddhi",
        "category": "Girl Child & Small Savings",
        "beneficiary_group": "Girl Child (< 10 yrs) & Parents",
        "implementing_level": "Central (Post Office / Authorised Banks)",
        "gender_specific": "Female (girl child)",
        "residence_scope": "All India (Indian resident)",
        "bpl_required": False,
    },
    "national_scholarship.txt": {
        "scheme_id": "national_scholarship",
        "short_name": "National Scholarship Portal",
        "category": "Education & Scholarships",
        "beneficiary_group": "Students (Class 1 to PhD)",
        "implementing_level": "Central + State Portals",
        "gender_specific": "All genders",
        "residence_scope": "All India (plus state portals)",
        "bpl_required": False,
    },
    "widow_pension.txt": {
        "scheme_id": "widow_pension",
        "short_name": "Widow Pension (NSAP)",
        "category": "Social Security & Pension",
        "beneficiary_group": "Widows (40–79 yrs, BPL)",
        "implementing_level": "Central (NSAP) + State Top-Up",
        "gender_specific": "Female (widow)",
        "residence_scope": "Rural & Urban (Central + State top-ups)",
        "bpl_required": True,
    },
    "old_age_pension.txt": {
        "scheme_id": "old_age_pension",
        "short_name": "Old Age Pension (NSAP)",
        "category": "Social Security & Pension",
        "beneficiary_group": "Senior Citizens (60+ yrs, BPL)",
        "implementing_level": "Central (NSAP) + State Top-Up",
        "gender_specific": "All genders",
        "residence_scope": "Rural & Urban (Central + State top-ups)",
        "bpl_required": True,
    },
}


def _read_document_text(path: Path) -> str:
    """Read raw text from a .txt or .pdf file on disk."""
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            return ""
    return ""


def _extract_labeled_sections(text: str) -> tuple[str, dict[str, list[str]]]:
    """Parse title line and `Label: content` lines dynamically from document text."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else "Unnamed Scheme"
    # Clean "- Sample summary..." suffix for display title while preserving raw check
    display_title = re.split(r"\s+-\s+Sample summary", title, flags=re.IGNORECASE)[0].strip()

    sections: dict[str, list[str]] = {}
    for ln in lines[1:]:
        m = re.match(r"^([A-Za-z0-9\s\.\-\(\)/]+?):\s*(.+)$", ln)
        if m:
            label = m.group(1).strip().lower()
            value = m.group(2).strip()
            sections.setdefault(label, []).append(value)
        else:
            sections.setdefault("notes", []).append(ln)
    return display_title, sections


def _join_matching_sections(sections: dict[str, list[str]], prefixes: tuple[str, ...]) -> str:
    parts: list[str] = []
    for key, vals in sections.items():
        if any(p in key for p in prefixes):
            parts.extend(vals)
    return " ".join(parts).strip()


def _parse_steps(text: str) -> list[str]:
    if not text:
        return []
    # Split numbered steps like "1. Foo 2. Bar"
    chunks = re.split(r"(?:^|\s)\d+\.\s+", text.strip())
    steps = [c.strip().rstrip(".") + "." for c in chunks if c.strip()]
    return steps if steps else [text]


def _parse_documents(text: str) -> list[str]:
    if not text:
        return []
    # Remove trailing advisory sentence such as "e-KYC is mandatory."
    main_part = text.split(".")[0]
    items = [item.strip() for item in main_part.split(",") if item.strip()]
    return items


def _extract_age_info(elig_text: str, ben_text: str) -> tuple[int | None, int | None, str]:
    combined = f"{elig_text} {ben_text}"
    m_range = re.search(r"aged?\s+(\d{1,3})\s*(?:to|-|–)\s*(\d{1,3})\s*years", combined, re.IGNORECASE)
    if m_range:
        amin, amax = int(m_range.group(1)), int(m_range.group(2))
        return amin, amax, f"{amin} to {amax} years (extracted from document)."
    m_below = re.search(r"below\s+(\d{1,3})\s*years", combined, re.IGNORECASE)
    if m_below:
        upper = int(m_below.group(1))
        return 0, upper - 1, f"Below {upper} years of age (extracted from document)."
    m_above = re.search(r"aged?\s+(\d{1,3})\s*years?\s*(?:and|or)\s*above", combined, re.IGNORECASE)
    if m_above:
        amin = int(m_above.group(1))
        return amin, None, f"{amin} years or above (extracted from document)."
    return None, None, "Not applicable (no age threshold specified in source document)."


def _extract_income_info(elig_text: str, full_text: str) -> tuple[int | None, str, bool | None]:
    lakh_matches = [float(x) for x in re.findall(r"Rs\s*(\d+(?:\.\d+)?)\s*lakh", elig_text, re.IGNORECASE)]
    bpl_found = bool(re.search(r"\bBPL\b|Below Poverty Line", elig_text, re.IGNORECASE))
    if lakh_matches:
        max_inr = int(max(lakh_matches) * 100_000)
        return max_inr, elig_text, True if bpl_found else False
    if bpl_found:
        return None, "Below Poverty Line (BPL) household required (state schemes may specify income limits).", True
    if "income tax" in full_text.lower() or "pension of rs 10,000" in full_text.lower():
        return None, "No fixed annual income cap; income-tax payers and pensioners >= Rs 10,000/month are excluded.", False
    if "secc 2011" in elig_text.lower():
        return None, "Based on SECC 2011 criteria / state extensions (no income cap for citizens aged 70+).", None
    return None, "Not applicable (no household income limit specified in source document).", False


def _extract_quantifiable_benefit(ben_text: str) -> tuple[str, int | None]:
    # Check annual Rs X,XXX per year
    m_yr = re.search(r"Rs\s*([\d,]+)\s*per\s*year", ben_text, re.IGNORECASE)
    if m_yr:
        val = int(m_yr.group(1).replace(",", ""))
        return f"Rs {val:,} / year (cash DBT)", val
    # Check Rs X lakh per family per year (health cover)
    m_lakh_yr = re.search(r"Rs\s*(\d+(?:\.\d+)?)\s*lakh\s*per\s*family\s*per\s*year", ben_text, re.IGNORECASE)
    if m_lakh_yr:
        val = int(float(m_lakh_yr.group(1)) * 100_000)
        return f"Up to Rs {val:,} / year (cover)", val
    # Check monthly Rs XXX per month (take starting central amount)
    m_mo = re.search(r"Rs\s*([\d,]+)\s*per\s*month", ben_text, re.IGNORECASE)
    if m_mo:
        mo_val = int(m_mo.group(1).replace(",", ""))
        return f"Rs {mo_val:,} / month (Rs {mo_val * 12:,} / yr central)", mo_val * 12
    # Check lump-sum Rs X.XX lakh (e.g., PMAY-Gramin plains)
    m_lakh = re.search(r"Rs\s*(\d+(?:\.\d+)?)\s*lakh", ben_text, re.IGNORECASE)
    if m_lakh:
        val = int(float(m_lakh.group(1)) * 100_000)
        return f"Rs {val:,} (central grant / subsidy)", val
    return "Varies / rate-based (not a fixed INR payout)", None


def _infer_category(text: str, fname: str) -> str:
    low = f"{fname} {text}".lower()
    if any(k in low for k in ("kisan", "farmer", "cultivable")):
        return "Agriculture & Farmer Welfare"
    if any(k in low for k in ("ayushman", "hospital", "health")):
        return "Health Insurance"
    if any(k in low for k in ("awas", "house", "pucca", "kutcha")):
        return "Housing"
    if any(k in low for k in ("sukanya", "girl child", "savings")):
        return "Girl Child & Small Savings"
    if any(k in low for k in ("scholarship", "student", "matric")):
        return "Education & Scholarships"
    if any(k in low for k in ("pension", "widow", "old age")):
        return "Social Security & Pension"
    return "General Welfare"


def parse_scheme_file(path: Path) -> SchemeMetadata:
    """Dynamically parse a scheme document from disk into SchemeMetadata."""
    raw_text = _read_document_text(path)
    hints = _TAXONOMY_HINTS.get(path.name, {})
    display_title, sections = _extract_labeled_sections(raw_text)

    benefits = _join_matching_sections(sections, ("benefit",))
    eligibility = _join_matching_sections(sections, ("eligibility",))
    exclusions_raw = _join_matching_sections(sections, ("exclusion",))
    documents_raw = _join_matching_sections(sections, ("document",))
    process_raw = _join_matching_sections(sections, ("application", "process"))
    purpose_raw = _join_matching_sections(sections, ("purpose", "about"))
    deposits_raw = _join_matching_sections(sections, ("deposit", "major schemes"))
    notes_raw = " ".join(sections.get("notes", []))

    urls = sorted(set(re.findall(r"https?://[^\s,]+", raw_text)))
    age_min, age_max, age_note = _extract_age_info(eligibility, benefits)
    inc_limit, inc_note, bpl_parsed = _extract_income_info(eligibility, raw_text)
    quant_label, quant_inr = _extract_quantifiable_benefit(benefits)

    exclusions = [e.strip() for e in exclusions_raw.split(";") if e.strip()] if exclusions_raw else []
    documents = _parse_documents(documents_raw)
    steps = _parse_steps(process_raw)

    conditions: list[str] = []
    if deposits_raw:
        conditions.append(deposits_raw)
    if notes_raw:
        conditions.append(notes_raw)
    if "e-kyc is mandatory" in documents_raw.lower():
        conditions.append("e-KYC is mandatory.")

    short_name = hints.get("short_name") or display_title.split("(")[0].strip()[:36]
    scheme_id = hints.get("scheme_id") or re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    category = hints.get("category") or _infer_category(raw_text, path.name)
    beneficiary_group = hints.get("beneficiary_group") or "Citizens (see document eligibility)"
    implementing_level = hints.get("implementing_level") or "Government Portal"

    keywords = sorted(
        {
            w
            for w in re.findall(r"[a-z0-9]+", raw_text.lower())
            if len(w) >= 4
        }
    )[:25]

    return SchemeMetadata(
        scheme_id=scheme_id,
        name=display_title,
        short_name=short_name,
        source_file=path.name,
        category=category,
        beneficiary_group=beneficiary_group,
        implementing_level=implementing_level,
        overview=purpose_raw or benefits or display_title,
        objective=purpose_raw or f"Deliver benefits under {short_name} as documented in {path.name}.",
        target_beneficiaries=eligibility or beneficiary_group,
        eligibility_summary=eligibility or "See source document for eligibility criteria.",
        age_min=age_min,
        age_max=age_max,
        age_rule_note=age_note,
        income_limit_inr=inc_limit,
        income_rule_note=inc_note,
        bpl_required=hints.get("bpl_required", bpl_parsed),
        gender_specific=hints.get("gender_specific", "See eligibility criteria"),
        residence_scope=hints.get("residence_scope", "As specified in document"),
        benefits_summary=benefits or "See source document for benefit details.",
        quantifiable_benefit_label=quant_label,
        quantifiable_annual_value_inr=quant_inr,
        exclusions=exclusions,
        documents_required=documents,
        application_process=steps,
        important_conditions=conditions,
        official_sources=urls or [f"Indexed from data/{path.name}"],
        keywords=keywords,
        word_count=len(raw_text.split()),
        is_sample_summary=("sample summary" in raw_text.lower()),
    )


def load_dynamic_schemes(data_dir: Path = DATA_DIR) -> tuple[SchemeMetadata, ...]:
    """Dynamically load and parse all .txt and .pdf scheme documents currently in data_dir."""
    if not data_dir.exists():
        return ()
    parsed: list[SchemeMetadata] = []
    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}:
            parsed.append(parse_scheme_file(path))
    return tuple(parsed)


def refresh_registry(data_dir: Path = DATA_DIR) -> tuple[SchemeMetadata, ...]:
    """Reload dynamic catalog exports from disk."""
    schemes = load_dynamic_schemes(data_dir)
    SCHEME_REGISTRY_LIST[:] = list(schemes)
    SOURCE_TO_SCHEME.clear()
    ID_TO_SCHEME.clear()
    for s in schemes:
        SOURCE_TO_SCHEME[s.source_file] = s
        ID_TO_SCHEME[s.scheme_id] = s
    return schemes


SCHEME_REGISTRY: tuple[SchemeMetadata, ...] = load_dynamic_schemes(DATA_DIR)
SCHEME_REGISTRY_LIST: list[SchemeMetadata] = list(SCHEME_REGISTRY)
SOURCE_TO_SCHEME: dict[str, SchemeMetadata] = {s.source_file: s for s in SCHEME_REGISTRY}
ID_TO_SCHEME: dict[str, SchemeMetadata] = {s.scheme_id: s for s in SCHEME_REGISTRY}


def get_scheme_by_id(scheme_id: str) -> SchemeMetadata | None:
    return ID_TO_SCHEME.get(scheme_id)


def get_scheme_by_source(source_file: str) -> SchemeMetadata | None:
    return SOURCE_TO_SCHEME.get(source_file)


def scan_data_directory(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Inspect real files present in data/ on disk."""
    if not data_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(data_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".pdf"}:
            continue
        text = _read_document_text(path)
        parsed = parse_scheme_file(path)
        records.append(
            {
                "file_name": path.name,
                "format": path.suffix.lower().lstrip(".").upper(),
                "size_bytes": path.stat().st_size,
                "word_count": len(text.split()) if text else 0,
                "line_count": len(text.splitlines()) if text else 0,
                "is_sample_summary": parsed.is_sample_summary,
                "scheme_id": parsed.scheme_id,
                "scheme_name": parsed.name,
            }
        )
    return records


def build_schemes_dataframe(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Build a live Pandas DataFrame dynamically from files currently present in data/."""
    schemes = load_dynamic_schemes(data_dir)
    disk_files = {rec["file_name"]: rec for rec in scan_data_directory(data_dir)}
    rows: list[dict[str, Any]] = []
    for scheme in schemes:
        file_info = disk_files.get(scheme.source_file, {})
        rows.append(
            {
                "scheme_id": scheme.scheme_id,
                "short_name": scheme.short_name,
                "name": scheme.name,
                "category": scheme.category,
                "beneficiary_group": scheme.beneficiary_group,
                "implementing_level": scheme.implementing_level,
                "age_min": scheme.age_min,
                "age_max": scheme.age_max,
                "has_age_rule": scheme.age_min is not None or scheme.age_max is not None,
                "income_limit_inr": scheme.income_limit_inr,
                "has_income_cap": scheme.income_limit_inr is not None,
                "bpl_required": scheme.bpl_required,
                "gender_specific": scheme.gender_specific,
                "residence_scope": scheme.residence_scope,
                "quantifiable_benefit_label": scheme.quantifiable_benefit_label,
                "quantifiable_annual_value_inr": scheme.quantifiable_annual_value_inr,
                "exclusions_count": len(scheme.exclusions),
                "documents_count": len(scheme.documents_required),
                "steps_count": len(scheme.application_process),
                "source_file": scheme.source_file,
                "source_present": scheme.source_file in disk_files,
                "format": file_info.get("format", "Missing"),
                "size_bytes": file_info.get("size_bytes", 0),
                "word_count": file_info.get("word_count", scheme.word_count),
                "is_sample_summary": file_info.get("is_sample_summary", scheme.is_sample_summary),
                "official_source": ", ".join(scheme.official_sources),
            }
        )
    return pd.DataFrame(rows)
