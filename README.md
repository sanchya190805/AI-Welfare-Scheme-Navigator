# AI Welfare Scheme Navigator

**AI Welfare Scheme Navigator** is a data-driven welfare intelligence platform combining **Hybrid Information Retrieval** (Sentence Transformers + FAISS + Okapi BM25 + Reciprocal Rank Fusion), **Retrieval-Augmented Generation** (Groq API), **Deterministic Explainable Eligibility Analysis**, **Knowledge Base Data Quality Auditing**, and **Live IR Benchmarking**.

## Schemes Covered

Grounded strictly in the 7 official scheme summary documents in `data/`:

1. **PM-KISAN** (`pm_kisan.txt`) — Agriculture & Farmer Welfare
2. **Ayushman Bharat PM-JAY** (`ayushman_bharat.txt`) — Health Insurance
3. **Pradhan Mantri Awas Yojana (PMAY)** (`pm_awas_yojana.txt`) — Housing (Urban 2.0 & Gramin)
4. **Sukanya Samriddhi Yojana (SSY)** (`sukanya_samriddhi.txt`) — Girl Child & Small Savings
5. **National Scholarship Portal (NSP)** (`national_scholarship.txt`) — Education & Scholarships
6. **Indira Gandhi National Widow Pension Scheme (IGNWPS)** (`widow_pension.txt`) — Social Security & Pension
7. **Indira Gandhi National Old Age Pension Scheme (IGNOAPS)** (`old_age_pension.txt`) — Social Security & Pension

## Architecture

```text
ai-welfare-navigator/
├── app.py                        # Streamlit multipage platform entrypoint (7 views)
├── ingest.py                     # CLI entrypoint to rebuild FAISS index + manifest
├── rag.py                        # Backward-compatible wrapper around src.rag_engine
├── data/                         # 7 scheme source documents (.txt; supports .pdf)
├── data_eval/
│   └── retrieval_eval_queries.json # Manually verified 14-query IR evaluation dataset
├── vectorstore/                  # Persisted FAISS index + manifest.json
├── src/
│   ├── config.py                 # Central paths, model config, cached embedding loader, env helpers
│   ├── scheme_catalog.py         # Structured scheme metadata & dynamic Pandas DataFrame builder
│   ├── ingestion.py              # Text cleaning, chunking (800/120), FAISS & manifest persistence
│   ├── retrieval.py              # Dense (FAISS), Sparse (BM25Okapi), and Reciprocal Rank Fusion (RRF)
│   ├── rag_engine.py             # Context-grounded Groq RAG pipeline with telemetry & error handling
│   ├── eligibility.py            # Deterministic rule-based eligibility engine & criteria tables
│   ├── analytics.py              # Corpus diagnostics, metadata audit, TF-IDF near-duplicate check
│   ├── evaluation.py             # Precision@K, Recall@K, MRR, Hit Rate@K, latency benchmarking
│   └── ui/                       # Modular Streamlit pages & theme
│       ├── theme.py
│       ├── pages_overview.py
│       ├── pages_explorer.py
│       ├── pages_eligibility.py
│       ├── pages_assistant.py
│       ├── pages_insights.py
│       ├── pages_evaluation.py
│       └── pages_knowledge_base.py
└── tests/
    └── test_platform.py          # Pytest suite for catalog, rules, retrieval, IR metrics, & RAG errors
```

## Key Platform Modules

1. **Overview**: Dynamically computed KPIs and Plotly visualizations (category distribution, eligibility rule structure heatmap, quantifiable benefits comparison, document complexity, and scheme summary table).
2. **Scheme Explorer**: Keyword search, category/beneficiary/age/income filters, structured detail view (explicitly separating *not applicable* from *not specified*), and side-by-side multi-scheme comparison.
3. **Eligibility Analyzer**: Deterministic, rule-based engine using only criteria documented in `data/`. Dynamically prompts only scheme-relevant attributes, never treats missing attributes as rejections (*Potentially Eligible — additional information required*), and renders a 4-column criteria breakdown table.
4. **AI Scheme Assistant**: Hybrid RAG console supporting Dense (FAISS), Sparse (BM25), and Hybrid (RRF) retrieval modes, multi-turn follow-up queries, source citations, and per-chunk score/latency inspection.
5. **Data Insights**: Corpus audit covering document formats, chunk size distribution, metadata completeness, missing PDF page-number notice for `.txt` files, and TF-IDF cosine near-duplicate detection (`scikit-learn`).
6. **Retrieval Evaluation**: Live IR benchmark comparing Dense, BM25, and Hybrid (RRF) on `data_eval/retrieval_eval_queries.json` (14 manually verified queries) using Precision@K, Recall@K, MRR, Hit Rate@K, and measured latency.
7. **Knowledge Base**: Document viewer, `manifest.json` indexing telemetry, and controlled vector-index rebuild button.

## Technology Stack

- **Frontend & Visualization**: Streamlit, Plotly, Pandas
- **Retrieval & Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`, FAISS (`faiss-cpu`), `rank-bm25`, Reciprocal Rank Fusion
- **NLP & Quality Analysis**: `scikit-learn` (TF-IDF cosine similarity), LangChain text splitters & loaders, `pypdf`
- **LLM Generation**: Groq API (`openai/gpt-oss-120b` via `langchain-groq`)
- **Testing**: `pytest`

## Setup & Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your GROQ_API_KEY in .env

python ingest.py                  # Builds vectorstore/ and vectorstore/manifest.json
streamlit run app.py              # Launches WelfareIQ at http://localhost:8501
```

### Run Tests

```bash
pytest -v
```

## Notes & Limitations

- The current `data/` directory ships with 7 starter `.txt` sample summaries rather than full official government PDFs; therefore page-level citations (`page <n>`) become active once official PDFs are added and re-indexed.
- The retrieval benchmark evaluates against 14 manually curated queries over the 7-document corpus (`15` chunks); because the corpus is compact, retrieval recall at `K=3` reaches `1.0` across all three methods on this starter corpus and becomes more differentiating as larger multi-page official PDFs are ingested.
