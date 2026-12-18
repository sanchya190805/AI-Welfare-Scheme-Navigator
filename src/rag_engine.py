"""Grounded RAG generation using HybridRetriever and Groq API."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_groq import ChatGroq

from src.config import DB_DIR, DEFAULT_LLM_MODEL, DEFAULT_TOP_K, EMBED_MODEL, get_groq_api_key
from src.retrieval import HybridRetriever, RetrievalMode, RetrievedChunk

GROUNDED_SYSTEM_PROMPT = """You are the AI Welfare Scheme Navigator assistant, an evidence-grounded Indian government welfare scheme advisor.
Answer ONLY using the retrieved document context provided below. Do not use outside knowledge, do not assume unstated eligibility thresholds, and do not fabricate policies, amounts, or URLs.

Rules:
1. If the retrieved context does not contain enough information to answer the question, respond clearly:
   "I could not find sufficient information in the indexed official documents to answer this."
2. If schemes conflict or differ across Urban/Rural or Central/State rules, state the distinction clearly based on the context.
3. For scheme recommendations or comparisons, structure your response cleanly with:
   - Summary / Direct Answer
   - Scheme Details (Eligibility, Benefits, Documents Required, Application Process where present in context)
   - Source Citations referencing the exact document filename (and page number if provided).
4. Keep the tone concise, objective, and analytical."""


@dataclass
class RAGResult:
    """Structured response from a RAG query."""

    query: str
    answer: str
    chunks: list[RetrievedChunk]
    mode: RetrievalMode
    retrieval_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    error: str | None = None
    model_name: str = DEFAULT_LLM_MODEL
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source metadata for grounded prompting."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        page_label = f", page {item.page_number}" if item.page_number is not None else ""
        blocks.append(f"[Chunk {idx} | Source: {item.source}{page_label}]\n{item.document.page_content}")
    return "\n\n---\n\n".join(blocks)


def format_history(chat_history: list[dict[str, str]] | None, max_turns: int = 4) -> str:
    """Format recent conversation turns for context-aware follow-up queries."""
    if not chat_history:
        return "None"
    recent = chat_history[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines) if lines else "None"


class WelfareRAG:
    """Hybrid RAG pipeline combining Dense + BM25 + RRF retrieval with Groq LLM."""

    def __init__(
        self,
        k: int = DEFAULT_TOP_K,
        model: str = DEFAULT_LLM_MODEL,
        db_dir: Path = DB_DIR,
        embed_model: str = EMBED_MODEL,
        retriever: HybridRetriever | None = None,
        llm_client: Any | None = None,
    ) -> None:
        self.k = k
        self.model = model
        self.retriever = retriever or HybridRetriever(db_dir=db_dir, embed_model=embed_model)
        self._llm_override = llm_client

    def _get_llm(self) -> Any:
        if self._llm_override is not None:
            return self._llm_override
        api_key = get_groq_api_key()
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing or still set to the placeholder value in .env. "
                "Add a valid Groq API key to generate grounded answers."
            )
        return ChatGroq(model=self.model, temperature=0, api_key=api_key)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int | None = None,
        source_filter: set[str] | None = None,
    ) -> list[tuple[Any, float]]:
        """Backward-compatible retrieval method returning (Document, score) tuples."""
        resp = self.retriever.retrieve(query=query, mode=mode, k=k or self.k, source_filter=source_filter)
        return [(c.document, c.final_score) for c in resp.chunks]

    def ask_detailed(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int | None = None,
        source_filter: set[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> RAGResult:
        """Run retrieval and grounded LLM generation with full telemetry and error handling."""
        t_start = time.perf_counter()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RAGResult(
                query="",
                answer="Please enter a non-empty question or scheme query.",
                chunks=[],
                mode=mode,
                retrieval_latency_ms=0.0,
                llm_latency_ms=0.0,
                total_latency_ms=0.0,
                error="Empty query provided.",
                model_name=self.model,
            )

        # Include prior user turns in retrieval query if follow-up is short/pronoun-heavy
        retrieval_query = cleaned_query
        if chat_history and len(cleaned_query.split()) <= 8:
            prior_user_msgs = [m["content"] for m in chat_history if m.get("role") == "user"]
            if prior_user_msgs:
                retrieval_query = f"{prior_user_msgs[-1]} {cleaned_query}"

        ret_resp = self.retriever.retrieve(
            query=retrieval_query,
            mode=mode,
            k=k or self.k,
            source_filter=source_filter,
        )

        if not ret_resp.chunks:
            return RAGResult(
                query=cleaned_query,
                answer="I could not find sufficient information in the indexed official documents to answer this.",
                chunks=[],
                mode=mode,
                retrieval_latency_ms=ret_resp.latency_ms,
                llm_latency_ms=0.0,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
                error=None,
                model_name=self.model,
            )

        context_text = format_context(ret_resp.chunks)
        history_text = format_history(chat_history)
        user_prompt = (
            f"{GROUNDED_SYSTEM_PROMPT}\n\n"
            f"Recent Conversation History:\n{history_text}\n\n"
            f"Retrieved Context:\n{context_text}\n\n"
            f"Current Question:\n{cleaned_query}"
        )

        t_llm = time.perf_counter()
        try:
            llm = self._get_llm()
            response = llm.invoke(user_prompt)
            answer_text = getattr(response, "content", str(response)).strip()
            llm_latency = round((time.perf_counter() - t_llm) * 1000, 2)
            return RAGResult(
                query=cleaned_query,
                answer=answer_text,
                chunks=ret_resp.chunks,
                mode=mode,
                retrieval_latency_ms=ret_resp.latency_ms,
                llm_latency_ms=llm_latency,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
                error=None,
                model_name=self.model,
            )
        except Exception as exc:
            llm_latency = round((time.perf_counter() - t_llm) * 1000, 2)
            return RAGResult(
                query=cleaned_query,
                answer="",
                chunks=ret_resp.chunks,
                mode=mode,
                retrieval_latency_ms=ret_resp.latency_ms,
                llm_latency_ms=llm_latency,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
                error=f"LLM generation unavailable: {exc}",
                model_name=self.model,
            )

    def ask(self, query: str) -> tuple[str, list[tuple[Any, float]]]:
        """Backward-compatible entrypoint returning (answer_text, [(Document, score)])."""
        res = self.ask_detailed(query)
        if res.error and not res.answer:
            raise RuntimeError(res.error)
        return res.answer, [(c.document, c.final_score) for c in res.chunks]


def profile_to_query(p: dict[str, Any]) -> str:
    """Turn structured profile fields into a natural-language query."""
    parts = [f"I am a {p['age']}-year-old {str(p['gender']).lower()}"]
    if p.get("occupation"):
        parts.append(f"working as {str(p['occupation']).lower()}")
    if p.get("state"):
        parts.append(f"from {p['state']}")
    if p.get("category"):
        parts.append(f"belonging to {p['category']} category")
    if p.get("income") is not None:
        parts.append(f"with annual family income of Rs {int(p['income']):,}")
    if p.get("extra"):
        parts.append(f". {p['extra']}")
    return " ".join(parts) + ". Which government schemes am I eligible for?"
