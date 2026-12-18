"""Comprehensive test suite for WelfareIQ (AI Welfare Scheme Navigator)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.analytics import compute_kb_diagnostics
from src.config import DATA_DIR, DB_DIR
from src.eligibility import evaluate_all_schemes, evaluate_scheme
from src.evaluation import compute_query_metrics, evaluate_retriever, load_eval_dataset
from src.ingestion import clean_text
from src.rag_engine import WelfareRAG, profile_to_query
from src.retrieval import HybridRetriever
from src.scheme_catalog import SCHEME_REGISTRY, build_schemes_dataframe, load_dynamic_schemes


def test_catalog_and_analytics_match_disk(tmp_path: Path):
    assert len(SCHEME_REGISTRY) == 7
    df = build_schemes_dataframe(DATA_DIR)
    assert len(df) == 7
    assert int(df["source_present"].sum()) == 7

    # Dynamic parsing test: adding a new .txt document dynamically updates catalog & DataFrame
    sample_doc = tmp_path / "test_scheme.txt"
    sample_doc.write_text(
        "Test Farmer Grant - Sample summary.\n"
        "Benefits: Rs 12,000 per year via DBT.\n"
        "Eligibility: Farmers aged 18 to 60 years with family income up to Rs 2 lakh.\n"
        "Documents Required: Aadhaar card, Bank passbook.\n"
        "Application Process: 1. Register online. 2. Verify Aadhaar.\n"
        "Official source: https://example.gov.in\n",
        encoding="utf-8",
    )
    dyn = load_dynamic_schemes(tmp_path)
    assert len(dyn) == 1
    assert dyn[0].age_min == 18 and dyn[0].age_max == 60
    assert dyn[0].income_limit_inr == 200_000
    assert dyn[0].quantifiable_annual_value_inr == 12_000
    assert len(dyn[0].documents_required) == 2
    assert len(dyn[0].application_process) == 2

    diag = compute_kb_diagnostics(DATA_DIR, DB_DIR)
    assert diag["total_source_files"] == 7
    assert diag["total_schemes_covered"] == 7
    assert diag["total_chunks"] >= 7
    assert diag["missing_metadata_count"] == 0
    assert diag["exact_duplicate_chunks"] == 0
    assert not diag["coverage_df"].empty


def test_clean_text():
    raw = "Hello\x00   world\n\n\n\nLine 2  "
    assert clean_text(raw) == "Hello world\n\nLine 2"


def test_eligibility_eligible_profiles():
    # PM-KISAN eligible
    r1 = evaluate_scheme(
        "pm_kisan",
        {
            "owns_cultivable_land": True,
            "is_institutional_landholder": False,
            "has_exclusion_category": False,
        },
    )
    assert r1.status == "Eligible"
    assert len(r1.failed_conditions) == 0

    # Ayushman Bharat 70+ universal route even if SECC is False
    r2 = evaluate_scheme("ayushman_bharat", {"age": 72, "secc_or_state_covered": False})
    assert r2.status == "Eligible"

    # PMAY-Urban LIG eligible
    r3 = evaluate_scheme(
        "pm_awas_yojana",
        {"residence_area": "Urban", "owns_pucca_house": False, "annual_income": 450_000},
    )
    assert r3.status == "Eligible"

    # Sukanya Samriddhi eligible
    r4 = evaluate_scheme(
        "sukanya_samriddhi",
        {
            "is_indian_resident": True,
            "has_girl_child": True,
            "girl_child_age": 6,
            "existing_ssy_accounts": 1,
        },
    )
    assert r4.status == "Eligible"

    # NSP SC Post-Matric eligible
    r5 = evaluate_scheme(
        "national_scholarship",
        {
            "is_indian_resident": True,
            "is_enrolled_student": True,
            "category": "SC",
            "annual_income": 200_000,
        },
    )
    assert r5.status == "Eligible"

    # IGNWPS & IGNOAPS eligible
    r6 = evaluate_scheme(
        "widow_pension",
        {"age": 62, "gender": "Female", "marital_status": "Widow", "is_bpl": True, "state": "Punjab"},
    )
    assert r6.status == "Eligible"

    r7 = evaluate_scheme("old_age_pension", {"age": 65, "is_bpl": True, "state": "Haryana"})
    assert r7.status == "Eligible"


def test_eligibility_ineligible_and_incomplete_profiles():
    # Excluded farmer should be Not Eligible
    ineligible = evaluate_scheme(
        "pm_kisan",
        {"owns_cultivable_land": True, "is_institutional_landholder": False, "has_exclusion_category": True},
    )
    assert ineligible.status == "Not Eligible"
    assert len(ineligible.failed_conditions) == 1

    # Incomplete Urban PMAY profile should NOT reject; must be Potentially Eligible
    incomplete = evaluate_scheme(
        "pm_awas_yojana",
        {"residence_area": "Urban", "annual_income": 250_000, "owns_pucca_house": None},
    )
    assert incomplete.status == "Potentially Eligible — additional information required"
    assert len(incomplete.missing_conditions) == 1

    # Breakdown table structure check
    rows = incomplete.criteria_table_rows
    assert all(
        set(r.keys()) == {"Eligibility Criterion", "User Profile", "Scheme Requirement", "Result"}
        for r in rows
    )

    # All-schemes scan ordering
    all_res = evaluate_all_schemes({"age": 72, "is_bpl": True})
    assert len(all_res) == 7
    statuses = [r.status for r in all_res]
    assert statuses[0] == "Eligible"


def test_ir_metrics_math():
    m = compute_query_metrics(
        retrieved_sources=["a.txt", "b.txt", "c.txt"],
        relevant_sources={"b.txt", "d.txt"},
        k=3,
    )
    assert m["precision_at_k"] == pytest.approx(1 / 3)
    assert m["recall_at_k"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)
    assert m["hit_rate_at_k"] == 1.0


def test_retrieval_modes_and_evaluation():
    retriever = HybridRetriever(db_dir=DB_DIR)
    for mode in ("dense", "sparse", "hybrid"):
        resp = retriever.retrieve("Ayushman Vay Vandana 70 years", mode=mode, k=3)
        assert len(resp.chunks) >= 1
        assert resp.latency_ms >= 0
        assert any(c.source == "ayushman_bharat.txt" for c in resp.chunks)

    empty_resp = retriever.retrieve("   ", mode="hybrid", k=3)
    assert empty_resp.chunks == []

    _, queries = load_eval_dataset()
    eval_out = evaluate_retriever(retriever, queries=queries, k=3)
    summary = eval_out["summary_df"]
    assert len(summary) == 3
    assert set(summary["mode_key"]) == {"dense", "sparse", "hybrid"}
    assert (summary["MRR"] > 0.5).all()


def test_rag_error_handling_and_mocked_llm(monkeypatch, tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        HybridRetriever(db_dir=tmp_path / "missing_vs")

    retriever = HybridRetriever(db_dir=DB_DIR)

    # Mock successful LLM
    class OkLLM:
        def invoke(self, prompt: str):
            assert "PM-KISAN" in prompt
            return SimpleNamespace(content="PM-KISAN provides Rs 6,000/year [Source: pm_kisan.txt].")

    rag_ok = WelfareRAG(retriever=retriever, llm_client=OkLLM())
    empty_res = rag_ok.ask_detailed("")
    assert empty_res.error == "Empty query provided."

    ok_res = rag_ok.ask_detailed("Tell me about PM-KISAN")
    assert ok_res.error is None
    assert "6,000" in ok_res.answer
    assert len(ok_res.chunks) > 0

    # Mock failing Groq API
    class FailingLLM:
        def invoke(self, prompt: str):
            raise RuntimeError("Simulated Groq API 503 error")

    rag_fail = WelfareRAG(retriever=retriever, llm_client=FailingLLM())
    fail_res = rag_fail.ask_detailed("Tell me about PM-KISAN")
    assert fail_res.error is not None
    assert "Simulated Groq API 503 error" in fail_res.error
    assert len(fail_res.chunks) > 0  # retrieval still succeeded

    # Missing API key handling
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_key_here")
    rag_nokey = WelfareRAG(retriever=retriever)
    nokey_res = rag_nokey.ask_detailed("Tell me about PM-KISAN")
    assert nokey_res.error is not None
    assert "GROQ_API_KEY" in nokey_res.error

    # profile_to_query compatibility
    q = profile_to_query({"age": 62, "gender": "Female", "state": "Punjab", "category": "General", "income": 120000})
    assert "62-year-old female" in q
