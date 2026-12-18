"""Knowledge base analytics, metadata quality audit, and duplicate detection."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DATA_DIR, DB_DIR, MANIFEST_PATH
from src.ingestion import load_raw_documents, read_manifest, split_documents
from src.scheme_catalog import build_schemes_dataframe, load_dynamic_schemes, scan_data_directory


def compute_kb_diagnostics(
    data_dir: Path = DATA_DIR,
    db_dir: Path = DB_DIR,
    manifest_path: Path = MANIFEST_PATH,
    similarity_threshold: float = 0.80,
) -> dict[str, Any]:
    """Inspect real documents, chunk statistics, metadata completeness, and chunk similarity."""
    disk_files = scan_data_directory(data_dir)
    docs, load_warnings = load_raw_documents(data_dir)
    chunks = split_documents(docs) if docs else []
    manifest = read_manifest(manifest_path)

    format_counts = Counter(f["format"] for f in disk_files)
    chunk_lengths = [len(c.page_content) for c in chunks]
    chunk_words = [len(c.page_content.split()) for c in chunks]

    # Metadata completeness audit
    required_meta_keys = ("source", "format", "scheme_id", "scheme_name", "chunk_id")
    missing_meta_records: list[dict[str, Any]] = []
    for c in chunks:
        missing = [k for k in required_meta_keys if not c.metadata.get(k)]
        if missing:
            missing_meta_records.append(
                {"chunk_id": c.metadata.get("chunk_id", "unknown"), "missing_keys": ", ".join(missing)}
            )

    # Page metadata audit (TXT files do not have PDF page numbers)
    chunks_without_page = sum(1 for c in chunks if "page" not in c.metadata)

    # Exact duplicate hash detection
    hash_counts = Counter(c.metadata.get("content_hash") for c in chunks)
    exact_duplicates = sum(count - 1 for count in hash_counts.values() if count > 1)

    # Near-duplicate detection via TF-IDF cosine similarity
    near_duplicates: list[dict[str, Any]] = []
    if len(chunks) >= 2:
        texts = [c.page_content for c in chunks]
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(texts)
        sim_matrix = cosine_similarity(tfidf)
        np.fill_diagonal(sim_matrix, 0.0)
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                sim = float(sim_matrix[i, j])
                if sim >= similarity_threshold:
                    near_duplicates.append(
                        {
                            "chunk_a": chunks[i].metadata.get("chunk_id"),
                            "chunk_b": chunks[j].metadata.get("chunk_id"),
                            "source_a": chunks[i].metadata.get("source"),
                            "source_b": chunks[j].metadata.get("source"),
                            "cosine_similarity": round(sim, 3),
                        }
                    )

    # Document-wise coverage table
    coverage_rows: list[dict[str, Any]] = []
    for f in disk_files:
        fname = f["file_name"]
        doc_chunks = [c for c in chunks if c.metadata.get("source") == fname]
        doc_chars = sum(len(c.page_content) for c in doc_chunks)
        doc_words = sum(len(c.page_content.split()) for c in doc_chunks)
        coverage_rows.append(
            {
                "Source File": fname,
                "Scheme": f["scheme_name"],
                "Format": f["format"],
                "Source Type": "Sample Summary (.txt)" if f["is_sample_summary"] else "Document",
                "File Size (Bytes)": f["size_bytes"],
                "Words": doc_words,
                "Characters": doc_chars,
                "Chunks": len(doc_chunks),
                "Avg Chunk Chars": round(doc_chars / len(doc_chunks), 1) if doc_chunks else 0.0,
            }
        )

    coverage_df = pd.DataFrame(coverage_rows)
    chunks_df = pd.DataFrame(
        [
            {
                "chunk_id": c.metadata.get("chunk_id"),
                "source": c.metadata.get("source"),
                "scheme_name": c.metadata.get("scheme_name"),
                "format": c.metadata.get("format"),
                "char_count": len(c.page_content),
                "word_count": len(c.page_content.split()),
                "has_page_number": "page" in c.metadata,
                "preview": c.page_content[:140].replace("\n", " ") + ("..." if len(c.page_content) > 140 else ""),
            }
            for c in chunks
        ]
    )

    schemes = load_dynamic_schemes(data_dir)
    schemes_df = build_schemes_dataframe(data_dir)
    index_exists = (db_dir / "index.faiss").exists() and (db_dir / "index.pkl").exists()

    return {
        "total_source_files": len(disk_files),
        "total_schemes_covered": int(schemes_df["source_present"].sum()) if not schemes_df.empty else 0,
        "total_registered_schemes": len(schemes),
        "total_loaded_docs": len(docs),
        "total_chunks": len(chunks),
        "avg_chunk_chars": round(sum(chunk_lengths) / len(chunk_lengths), 1) if chunk_lengths else 0.0,
        "min_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
        "max_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
        "avg_chunk_words": round(sum(chunk_words) / len(chunk_words), 1) if chunk_words else 0.0,
        "formats": dict(format_counts),
        "sample_summary_count": sum(1 for f in disk_files if f["is_sample_summary"]),
        "chunks_without_page_number": chunks_without_page,
        "missing_metadata_count": len(missing_meta_records),
        "missing_metadata_records": missing_meta_records,
        "exact_duplicate_chunks": exact_duplicates,
        "near_duplicate_pairs": near_duplicates,
        "coverage_df": coverage_df,
        "chunks_df": chunks_df,
        "schemes_df": schemes_df,
        "top_terms_df": compute_top_terms_per_document(docs),
        "load_warnings": load_warnings,
        "index_exists": index_exists,
        "manifest": manifest,
    }


def compute_top_terms_per_document(docs: list[Any], top_n: int = 6) -> pd.DataFrame:
    """Extract top TF-IDF domain keywords per source document using scikit-learn."""
    if not docs:
        return pd.DataFrame(columns=["Source File", "Scheme", "Top TF-IDF Terms"])

    by_source: dict[str, dict[str, Any]] = {}
    for d in docs:
        src = str(d.metadata.get("source", "unknown"))
        entry = by_source.setdefault(
            src,
            {"scheme": str(d.metadata.get("scheme_name", src)), "texts": []},
        )
        entry["texts"].append(d.page_content)

    sources = sorted(by_source.keys())
    corpus = [" ".join(by_source[s]["texts"]) for s in sources]
    if len(corpus) < 2:
        return pd.DataFrame(
            [
                {
                    "Source File": s,
                    "Scheme": by_source[s]["scheme"],
                    "Top TF-IDF Terms": ", ".join(corpus[0].split()[:top_n]),
                }
                for s in sources
            ]
        )

    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b")
    mat = vec.fit_transform(corpus)
    feature_names = np.array(vec.get_feature_names_out())

    rows: list[dict[str, str]] = []
    for idx, src in enumerate(sources):
        scores = mat[idx].toarray().ravel()
        top_indices = scores.argsort()[::-1][:top_n]
        terms = [f"{feature_names[i]} ({scores[i]:.2f})" for i in top_indices if scores[i] > 0]
        rows.append(
            {
                "Source File": src,
                "Scheme": by_source[src]["scheme"],
                "Top TF-IDF Terms": ", ".join(terms),
            }
        )
    return pd.DataFrame(rows)
