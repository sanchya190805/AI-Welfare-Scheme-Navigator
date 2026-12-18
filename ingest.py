"""Build the FAISS vector store from documents in data/ (PDF or TXT)."""
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, DB_DIR, EMBED_MODEL
from src.ingestion import build_knowledge_base, clean_text, load_raw_documents

# Preserve original module constants/functions for backward compatibility
clean = clean_text
load_docs = lambda: load_raw_documents(DATA_DIR)[0]


def main() -> None:
    manifest = build_knowledge_base(
        data_dir=DATA_DIR,
        db_dir=DB_DIR,
        embed_model=EMBED_MODEL,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    print(f"Indexed {manifest['unique_sources_count']} source files ({manifest['chunks_count']} chunks)")
    print(f"Saved vector store and manifest to {DB_DIR}/")


if __name__ == "__main__":
    main()
