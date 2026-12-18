"""Document loading, cleaning, chunking, and FAISS/manifest persistence."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, DB_DIR, EMBED_MODEL, MANIFEST_PATH, load_embeddings
from src.scheme_catalog import SOURCE_TO_SCHEME


def clean_text(text: str) -> str:
    """Normalize null bytes, horizontal whitespace, and excessive blank lines."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_raw_documents(data_dir: Path = DATA_DIR) -> tuple[list[Document], list[str]]:
    """Load and clean all .pdf and .txt documents from data_dir."""
    if not data_dir.exists():
        return [], [f"Data directory not found: {data_dir}"]

    docs: list[Document] = []
    warnings: list[str] = []

    for f in sorted(data_dir.iterdir()):
        if not f.is_file():
            continue
        suffix = f.suffix.lower()
        try:
            if suffix == ".pdf":
                loaded = PyPDFLoader(str(f)).load()
            elif suffix == ".txt":
                loaded = TextLoader(str(f), encoding="utf-8").load()
            else:
                continue
        except Exception as exc:
            warnings.append(f"Failed to load {f.name}: {exc}")
            continue

        matched_scheme = SOURCE_TO_SCHEME.get(f.name)
        for idx, doc in enumerate(loaded):
            doc.page_content = clean_text(doc.page_content)
            doc.metadata["source"] = f.name
            doc.metadata["format"] = suffix.lstrip(".").upper()
            doc.metadata["scheme_id"] = matched_scheme.scheme_id if matched_scheme else f.stem
            doc.metadata["scheme_name"] = matched_scheme.name if matched_scheme else f.stem
            doc.metadata["doc_part"] = idx
            if suffix == ".txt" and "page" not in doc.metadata:
                doc.metadata["page_note"] = "Sample text summary (no page numbers)"

        non_empty = [d for d in loaded if d.page_content]
        if not non_empty:
            warnings.append(f"No readable text extracted from {f.name}")
        docs.extend(non_empty)

    return docs, warnings


def split_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks and attach chunk-level metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'doc')}::chunk_{idx}"
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["char_count"] = len(text)
        chunk.metadata["word_count"] = len(text.split())
        chunk.metadata["content_hash"] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return chunks


def build_manifest(
    docs: list[Document],
    chunks: list[Document],
    embed_model: str = EMBED_MODEL,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Create a factual indexing manifest from actual processed documents and chunks."""
    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    formats: dict[str, int] = {}
    for s in sources:
        fmt = next((d.metadata.get("format", "UNKNOWN") for d in docs if d.metadata.get("source") == s), "UNKNOWN")
        formats[fmt] = formats.get(fmt, 0) + 1

    return {
        "indexed_at_utc": datetime.now(timezone.utc).isoformat(),
        "embed_model": embed_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "documents_count": len(docs),
        "unique_sources_count": len(sources),
        "sources": sources,
        "formats": formats,
        "chunks_count": len(chunks),
        "avg_chunk_chars": round(sum(len(c.page_content) for c in chunks) / max(len(chunks), 1), 1),
    }


def read_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any] | None:
    """Read the last recorded indexing manifest if available."""
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_knowledge_base(
    data_dir: Path = DATA_DIR,
    db_dir: Path = DB_DIR,
    embed_model: str = EMBED_MODEL,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Load documents, chunk them, build FAISS vector store, and save manifest."""
    docs, warnings = load_raw_documents(data_dir)
    if not docs:
        raise RuntimeError(f"No readable PDF/TXT documents found in {data_dir}")

    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = load_embeddings(embed_model)
    db_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(db_dir))

    manifest = build_manifest(
        docs=docs,
        chunks=chunks,
        embed_model=embed_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    manifest["warnings"] = warnings
    (db_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
