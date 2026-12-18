"""Information Retrieval evaluation module (Precision@K, Recall@K, MRR, Hit Rate@K)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import EVAL_DATASET_PATH
from src.retrieval import HybridRetriever, RetrievalMode

MODES: tuple[RetrievalMode, ...] = ("dense", "sparse", "hybrid")


@dataclass
class EvalQuery:
    query_id: str
    query: str
    category: str
    relevant_sources: list[str]


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> tuple[dict[str, Any], list[EvalQuery]]:
    """Load the manually verified retrieval evaluation dataset."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    queries = [
        EvalQuery(
            query_id=item["query_id"],
            query=item["query"],
            category=item["category"],
            relevant_sources=list(item["relevant_sources"]),
        )
        for item in raw.get("queries", [])
    ]
    return raw, queries


def compute_query_metrics(
    retrieved_sources: list[str],
    relevant_sources: set[str],
    k: int,
) -> dict[str, float]:
    """Compute source-level Precision@K, Recall@K, MRR, and Hit Rate@K for one query.

    Retrieved chunk lists are deduplicated by source file preserving first-hit rank,
    because multiple chunks can belong to the same official scheme document.
    """
    dedup_sources: list[str] = []
    for src in retrieved_sources:
        if src not in dedup_sources:
            dedup_sources.append(src)
    top_k_sources = dedup_sources[:k]

    hits = sum(1 for src in top_k_sources if src in relevant_sources)
    precision_at_k = hits / max(k, 1)
    recall_at_k = hits / max(len(relevant_sources), 1)
    hit_rate_at_k = 1.0 if hits > 0 else 0.0

    rr = 0.0
    for rank, src in enumerate(top_k_sources, start=1):
        if src in relevant_sources:
            rr = 1.0 / rank
            break

    return {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr": rr,
        "hit_rate_at_k": hit_rate_at_k,
    }


def evaluate_retriever(
    retriever: HybridRetriever,
    queries: list[EvalQuery] | None = None,
    k: int = 3,
    modes: tuple[RetrievalMode, ...] = MODES,
) -> dict[str, Any]:
    """Run live retrieval evaluation across Dense, BM25, and Hybrid RRF modes."""
    if queries is None:
        _, queries = load_eval_dataset()

    per_query_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mode in modes:
        mode_rows: list[dict[str, Any]] = []
        for eq in queries:
            resp = retriever.retrieve(eq.query, mode=mode, k=max(k * 2, 5))
            retrieved_sources = [c.source for c in resp.chunks]
            metrics = compute_query_metrics(retrieved_sources, set(eq.relevant_sources), k=k)
            row = {
                "Query ID": eq.query_id,
                "Category": eq.category,
                "Query": eq.query,
                "Mode": mode.upper() if mode != "hybrid" else "Hybrid (RRF)",
                "mode_key": mode,
                "Expected Sources": ", ".join(eq.relevant_sources),
                "Top Retrieved Sources": ", ".join(dict.fromkeys(retrieved_sources[:k])),
                "Chunks Returned": len(resp.chunks),
                "Precision@K": round(metrics["precision_at_k"], 4),
                "Recall@K": round(metrics["recall_at_k"], 4),
                "MRR": round(metrics["mrr"], 4),
                "Hit Rate@K": round(metrics["hit_rate_at_k"], 4),
                "Latency (ms)": resp.latency_ms,
            }
            mode_rows.append(row)
            per_query_rows.append(row)

        mode_df = pd.DataFrame(mode_rows)
        summary_rows.append(
            {
                "Retrieval Method": mode.upper() if mode != "hybrid" else "Hybrid (RRF)",
                "mode_key": mode,
                "Queries": len(mode_rows),
                "K": k,
                "Mean Precision@K": round(float(mode_df["Precision@K"].mean()), 4),
                "Mean Recall@K": round(float(mode_df["Recall@K"].mean()), 4),
                "MRR": round(float(mode_df["MRR"].mean()), 4),
                "Hit Rate@K": round(float(mode_df["Hit Rate@K"].mean()), 4),
                "Avg Latency (ms)": round(float(mode_df["Latency (ms)"].mean()), 2),
                "P95 Latency (ms)": round(float(mode_df["Latency (ms)"].quantile(0.95)), 2),
            }
        )

    return {
        "k": k,
        "summary_df": pd.DataFrame(summary_rows),
        "per_query_df": pd.DataFrame(per_query_rows),
        "total_indexed_chunks": len(retriever.corpus_documents),
        "total_indexed_sources": len(retriever.sources),
    }
