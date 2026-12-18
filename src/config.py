"""Central configuration for WelfareIQ (AI Welfare Scheme Navigator)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_DIR = PROJECT_ROOT / "vectorstore"
MANIFEST_PATH = DB_DIR / "manifest.json"
EVAL_DATASET_PATH = PROJECT_ROOT / "data_eval" / "retrieval_eval_queries.json"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 5
RRF_K = 60

APP_BRAND_NAME = "AI Welfare Scheme Navigator"
APP_SUBTITLE = "RAG, Hybrid Search & Deterministic Eligibility Platform"
APP_LEGACY_NAME = "AI Welfare Scheme Navigator"


def load_environment() -> None:
    """Load environment variables from .env without overriding existing process env."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def get_groq_api_key() -> str | None:
    """Return configured Groq API key if present and non-placeholder."""
    load_environment()
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key or key == "your_groq_key_here":
        return None
    return key


def load_embeddings(embed_model: str = EMBED_MODEL):
    """Load HuggingFaceEmbeddings, using local cache directly when already downloaded."""
    from huggingface_hub import try_to_load_from_cache
    from langchain_huggingface import HuggingFaceEmbeddings

    cached = try_to_load_from_cache(repo_id=embed_model, filename="modules.json")
    if isinstance(cached, str):
        try:
            return HuggingFaceEmbeddings(
                model_name=embed_model,
                model_kwargs={"local_files_only": True},
            )
        except Exception:
            pass
    return HuggingFaceEmbeddings(model_name=embed_model)
