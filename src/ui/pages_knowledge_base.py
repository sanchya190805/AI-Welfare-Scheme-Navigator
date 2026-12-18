"""Knowledge Base management, document inspection, and controlled re-indexing page."""
from __future__ import annotations

import streamlit as st

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, DB_DIR, EMBED_MODEL
from src.ingestion import build_knowledge_base
from src.scheme_catalog import scan_data_directory
from src.ui.theme import render_page_header


def render_knowledge_base_page(diagnostics: dict, on_reindexed: callable) -> None:
    """Render Knowledge Base document inspector and controlled re-indexing interface."""
    render_page_header(
        kicker="Corpus & Index Administration",
        title="Knowledge Base Management",
        subtitle=(
            "Inspect indexed government scheme source documents, review vector index status, "
            "and trigger controlled re-indexing when documents in data/ change."
        ),
    )

    manifest = diagnostics.get("manifest")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vector Index Present", "Yes" if diagnostics["index_exists"] else "No")
    c2.metric("Embedding Model", EMBED_MODEL.split("/")[-1])
    c3.metric("Chunk Config", f"{CHUNK_SIZE} / {CHUNK_OVERLAP}")
    c4.metric("Indexed Chunks", diagnostics["total_chunks"])

    if manifest:
        st.success(
            f"Last recorded rebuild: `{manifest.get('indexed_at_utc', 'Unknown')}` • "
            f"{manifest.get('unique_sources_count', '?')} source files → {manifest.get('chunks_count', '?')} chunks."
        )
    else:
        st.warning(
            "No `vectorstore/manifest.json` found for the existing index (it was built before manifest tracking). "
            "Run a controlled rebuild below to record an indexing manifest and attach enriched chunk IDs."
        )

    st.subheader("Controlled Re-Indexing")
    st.caption(
        f"Reads all `.pdf` and `.txt` files from `{DATA_DIR}`, chunks text ({CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap), "
        f"rebuilds FAISS in `{DB_DIR}`, and updates `manifest.json`."
    )
    if st.button("Rebuild Vector Index from data/", type="primary"):
        with st.spinner("Re-indexing documents and regenerating FAISS vector store..."):
            try:
                new_manifest = build_knowledge_base()
                on_reindexed()
                st.success(
                    f"Re-indexed {new_manifest['unique_sources_count']} files into "
                    f"{new_manifest['chunks_count']} chunks at {new_manifest['indexed_at_utc']}."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Re-indexing failed: {exc}")

    st.markdown("---")
    st.subheader("Source Document Inspector")
    files = scan_data_directory(DATA_DIR)
    if not files:
        st.warning("No PDF or TXT documents found in `data/`.")
        return

    selected_file = st.selectbox("Select source document", [f["file_name"] for f in files])
    file_meta = next(f for f in files if f["file_name"] == selected_file)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Format", file_meta["format"])
    m2.metric("Size", f"{file_meta['size_bytes']} B")
    m3.metric("Words", file_meta["word_count"] if file_meta["word_count"] is not None else "PDF")
    m4.metric("Source Type", "Sample Summary" if file_meta["is_sample_summary"] else "Document")

    target_path = DATA_DIR / selected_file
    if target_path.suffix.lower() == ".txt":
        st.text_area(
            f"Document Contents — {selected_file}",
            value=target_path.read_text(encoding="utf-8", errors="ignore"),
            height=240,
            disabled=True,
        )
    else:
        st.info("PDF file detected. Extracted text chunks are inspectable in the Data Insights tab.")
