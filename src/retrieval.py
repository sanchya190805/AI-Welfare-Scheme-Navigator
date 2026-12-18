"""Hybrid information retrieval: Dense (FAISS), Sparse (BM25), and RRF fusion."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import DB_DIR, DEFAULT_TOP_K, EMBED_MODEL, RRF_K, load_embeddings

RetrievalMode = Literal["hybrid", "dense", "sparse"]


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving numbers and scheme codes (e.g. 80c, 70, 2011)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _doc_key(doc: Document, fallback_idx: int = 0) -> str:
    """Stable identifier for a chunk across dense and sparse retrievers."""
    if "chunk_id" in doc.metadata:
        return str(doc.metadata["chunk_id"])
    source = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page", "")
    return f"{source}:{page}:{hash(doc.page_content)}:{fallback_idx}"


@dataclass
class RetrievedChunk:
    """Unified retrieval result carrying dense, sparse, and fused RRF scores."""

    document: Document
    chunk_id: str
    source: str
    page_number: int | None
    dense_rank: int | None = None
    dense_distance: float | None = None
    sparse_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    final_score: float = 0.0
    mode: RetrievalMode = "hybrid"


@dataclass
class RetrievalResponse:
    """Container for retrieval hits and execution telemetry."""

    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    latency_ms: float
    total_indexed_chunks: int
    total_indexed_sources: int


class BM25ChunkIndex:
    """Okapi BM25 index over the exact chunk corpus stored in the vector store."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.doc_keys = [_doc_key(doc, i) for i, doc in enumerate(documents)]
        self.tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if documents else None

    def search(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        source_filter: set[str] | None = None,
    ) -> list[tuple[Document, float, str]]:
        """Return top-k (Document, bm25_score, chunk_key) sorted by descending BM25 score."""
        if not self.bm25 or not query.strip():
            return []
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        candidates: list[tuple[Document, float, str]] = []
        for idx, score in enumerate(scores):
            doc = self.documents[idx]
            if source_filter and doc.metadata.get("source") not in source_filter:
                continue
            if score > 0:
                candidates.append((doc, float(score), self.doc_keys[idx]))
        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[:k]


def reciprocal_rank_fusion(
    dense_results: list[tuple[Document, float, str]],
    sparse_results: list[tuple[Document, float, str]],
    k: int = RRF_K,
    top_n: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, RetrievedChunk] = {}

    for rank, (doc, distance, key) in enumerate(dense_results, start=1):
        page_num = (int(doc.metadata["page"]) + 1) if "page" in doc.metadata else None
        entry = fused.get(key)
        if entry is None:
            entry = RetrievedChunk(
                document=doc,
                chunk_id=key,
                source=str(doc.metadata.get("source", "unknown")),
                page_number=page_num,
                rrf_score=0.0,
                mode="hybrid",
            )
            fused[key] = entry
        entry.dense_rank = rank
        entry.dense_distance = float(distance)
        entry.rrf_score = (entry.rrf_score or 0.0) + 1.0 / (k + rank)

    for rank, (doc, bm25_score, key) in enumerate(sparse_results, start=1):
        page_num = (int(doc.metadata["page"]) + 1) if "page" in doc.metadata else None
        entry = fused.get(key)
        if entry is None:
            entry = RetrievedChunk(
                document=doc,
                chunk_id=key,
                source=str(doc.metadata.get("source", "unknown")),
                page_number=page_num,
                rrf_score=0.0,
                mode="hybrid",
            )
            fused[key] = entry
        entry.sparse_rank = rank
        entry.bm25_score = float(bm25_score)
        entry.rrf_score = (entry.rrf_score or 0.0) + 1.0 / (k + rank)

    results = list(fused.values())
    for item in results:
        item.final_score = float(item.rrf_score or 0.0)
    results.sort(
        key=lambda item: (
            item.final_score,
            -(item.dense_rank or 10**6),
            -(item.sparse_rank or 10**6),
        ),
        reverse=True,
    )
    return results[:top_n]


class HybridRetriever:
    """Unified Dense (FAISS), Sparse (BM25), and Hybrid (RRF) retriever."""

    def __init__(
        self,
        db_dir: Path = DB_DIR,
        embed_model: str = EMBED_MODEL,
        rrf_k: int = RRF_K,
    ) -> None:
        if not (db_dir / "index.faiss").exists():
            raise FileNotFoundError(
                f"Vector store not found at {db_dir}. Run `python ingest.py` or rebuild the Knowledge Base."
            )
        self.db_dir = db_dir
        self.embed_model = embed_model
        self.rrf_k = rrf_k
        self.embeddings = load_embeddings(embed_model)
        self.db = FAISS.load_local(
            str(db_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.corpus_documents: list[Document] = list(self.db.docstore._dict.values())
        # Ensure stable chunk_id exists even on legacy pre-existing FAISS indexes
        for idx, doc in enumerate(self.corpus_documents):
            if "chunk_id" not in doc.metadata:
                source = doc.metadata.get("source", "unknown")
                doc.metadata["chunk_id"] = f"{source}::chunk_{idx}"
        self.bm25_index = BM25ChunkIndex(self.corpus_documents)
        self.sources = sorted({str(d.metadata.get("source", "unknown")) for d in self.corpus_documents})

    def _dense_search(
        self,
        query: str,
        k: int,
        source_filter: set[str] | None = None,
    ) -> list[tuple[Document, float, str]]:
        fetch_k = max(k * 3, len(self.corpus_documents)) if source_filter else k
        raw = self.db.similarity_search_with_score(query, k=fetch_k)
        filtered: list[tuple[Document, float, str]] = []
        for idx, (doc, distance) in enumerate(raw):
            if source_filter and doc.metadata.get("source") not in source_filter:
                continue
            filtered.append((doc, float(distance), _doc_key(doc, idx)))
            if len(filtered) >= k:
                break
        return filtered

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int = DEFAULT_TOP_K,
        source_filter: set[str] | None = None,
    ) -> RetrievalResponse:
        """Execute dense, sparse, or hybrid (RRF) retrieval and capture timing."""
        t0 = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RetrievalResponse(
                query="",
                mode=mode,
                chunks=[],
                latency_ms=0.0,
                total_indexed_chunks=len(self.corpus_documents),
                total_indexed_sources=len(self.sources),
            )

        candidate_k = max(k * 2, 10)
        if mode == "dense":
            dense_hits = self._dense_search(cleaned_query, k=k, source_filter=source_filter)
            chunks = [
                RetrievedChunk(
                    document=doc,
                    chunk_id=key,
                    source=str(doc.metadata.get("source", "unknown")),
                    page_number=(int(doc.metadata["page"]) + 1) if "page" in doc.metadata else None,
                    dense_rank=rank,
                    dense_distance=dist,
                    final_score=1.0 / (1.0 + dist),
                    mode="dense",
                )
                for rank, (doc, dist, key) in enumerate(dense_hits, start=1)
            ]
        elif mode == "sparse":
            sparse_hits = self.bm25_index.search(cleaned_query, k=k, source_filter=source_filter)
            chunks = [
                RetrievedChunk(
                    document=doc,
                    chunk_id=key,
                    source=str(doc.metadata.get("source", "unknown")),
                    page_number=(int(doc.metadata["page"]) + 1) if "page" in doc.metadata else None,
                    sparse_rank=rank,
                    bm25_score=score,
                    final_score=score,
                    mode="sparse",
                )
                for rank, (doc, score, key) in enumerate(sparse_hits, start=1)
            ]
        else:
            dense_hits = self._dense_search(cleaned_query, k=candidate_k, source_filter=source_filter)
            sparse_hits = self.bm25_index.search(cleaned_query, k=candidate_k, source_filter=source_filter)
            chunks = reciprocal_rank_fusion(dense_hits, sparse_hits, k=self.rrf_k, top_n=k)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return RetrievalResponse(
            query=cleaned_query,
            mode=mode,
            chunks=chunks,
            latency_ms=latency_ms,
            total_indexed_chunks=len(self.corpus_documents),
            total_indexed_sources=len(self.sources),
        )
