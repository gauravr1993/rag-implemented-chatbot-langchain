# 🌾 Agribot — Agricultural RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built for farmers in Jharkhand, India. Agribot answers crop, pest, and agricultural queries grounded in district-level agricultural data using a hybrid retrieval pipeline.

---

## Architecture

```
User Query
    │
    ▼
Query
    │
    ▼
Hybrid Retriever
    ├── Qdrant (Dense) ──────── Semantic similarity via sentence-transformers
    └── BM25 (Sparse) ──────── Keyword matching via rank_bm25
    │   Ensemble weights: [0.7, 0.3]
    ▼
Cross-encoder reranking (top 5)
    │
    ▼
LLM (openai/gpt-oss-120b via Groq)
    │
    ▼
Response + Source Citations
    │
    ▼
User Feedback → Supabase
```

---

## Key Design Decisions

### Why Hybrid Search (Qdrant + BM25)?

Dense retrieval (Qdrant) fails on exact keyword queries — local crop names, specific disease terms, or district names that the embedding model hasn't seen frequently. Sparse retrieval (BM25) fails on semantic queries where the user paraphrases ("leaves turning yellow" vs "chlorosis"). Combining both with 0.7/0.3 weighting covers both failure modes.

### Why MMR over Similarity Search?

Maximal Marginal Relevance (`fetch_k=20, k=5, lambda=0.7`) retrieves diverse chunks rather than the top-5 most similar. Without MMR, retrieval returns near-duplicate chunks from the same document section, wasting the context window. MMR balances relevance with diversity.

### Why `all-mpnet-base-v2`?

Better semantic accuracy than `all-MiniLM-L6-v2` at the cost of slightly higher latency. Since agricultural queries require precise domain understanding (e.g. distinguishing between crop varieties), accuracy was prioritised over speed. A domain-fine-tuned embedding model on agricultural text would further improve retrieval quality.

### How are reports chunked?

Ingestion keeps the existing section-aware splitter. It splits long sections at 600 characters with a 50-character overlap and prefixes each passage with its district and section.

## Features

- **Hybrid Retrieval** — Qdrant (dense) + BM25 (sparse) with configurable ensemble weights
- **Document Deduplication** — Path-based UUIDs and SHA-256 hashes track new, changed, and deleted reports in SQLite
- **User Feedback Loop** — thumbs up/down logged to Supabase for continuous improvement
- **Dual Interface** — Streamlit UI for farmers, FastAPI for programmatic access
- **Incremental Indexing** — add new documents without rebuilding the full vector store
- **Structured Logging** — request/response logging via Python logging module
- **Input Validation** — Pydantic-based query validation (length, empty input)
- **Containerised** — Docker + dockerignore for consistent deployment

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | openai/gpt-oss-120b (via Groq API) |
| Embeddings | sentence-transformers/all-mpnet-base-v2 |
| Vector Store | Qdrant (local disk) |
| Sparse Retrieval | BM25 (rank_bm25) |
| Framework | LangChain |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Feedback Store | Supabase (PostgreSQL) |
| Evaluation | Pytest golden retrieval benchmark and end-to-end evaluation |
| Containerisation | Docker |

---

## Project Structure

```
├── src/
│   ├── main.py              # FastAPI app, lifespan, middleware
│   ├── api.py               # Chat endpoint
│   ├── qa_chain.py          # LLM, hybrid retrieval, reranking
│   ├── pipeline.py          # Orchestrates doc loading → retriever
│   ├── vector_store.py      # Local Qdrant store and dense retrieval
│   ├── ingest.py            # Incremental report synchronization
│   ├── manifest.py          # SQLite manifest and path-based UUIDs
│   ├── models.py            # Pydantic schemas
│   └── config.py            # Data path and embedding model
├── utils/
│   └── supabase_client.py   # Supabase client
├── evals/                   # Golden retrieval, metrics and ingestion tests
├── eval_scripts/
│   ├── compare_retrieval.py # Compare retrieval configurations
│   ├── test_rag.py          # Evaluate generated answers
│   └── retrievers/          # Reference datasets and legacy command entry points
├── tests/
│   └── test_api.py          # API tests
├── data/
│   └── dicra/               # Jharkhand district agricultural data
├── chat.py                  # Streamlit UI
├── Dockerfile
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- Groq API key (free tier works)
- Supabase project (for feedback logging)

### Setup

```bash

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
# Create .env with the environment variables listed below
```

### Environment Variables

```env
GROQ_API_KEY=your_groq_api_key
SUPABASE_URL=your_supabase_url
SUPABASE_PUBLISHABLE_KEY=your_publishable_key
```

### Supabase ingestion history

Run `sql/ingestion_audit.sql` in the Supabase SQL Editor. Configure
`SUPABASE_URL` and the server-only `SUPABASE_SERVICE_ROLE_KEY` for the default audit table permissions.
If the server key is absent, ingestion uses `SUPABASE_PUBLISHABLE_KEY`; the
unsigned client needs SELECT, INSERT and UPDATE grants for the anon role,
plus applicable policies when RLS is enabled.
Feedback continues to use the publishable key. Each ingestion run queues its
summary and changed or failed file events in the manifest database. At the end
of a run, the uploader retries queued writes in order. Inspect
`public.ingestion_runs` and `public.ingestion_events` in the Table Editor.
A run interrupted before finalization has status `running` and no finish time.

### Local ingestion and retrieval evaluation

Run `make ingest` to synchronize UTF-8 text reports in `data/dicra` into
`qdrant_data/` and `manifest.db`. A renamed file counts as a deletion and an
addition. Keep these two state locations together when backing up the index.
Local Qdrant permits one process to own the storage directory at a time.
Stop the serving process before running a separate ingestion or evaluation job.

Run `make eval` to ingest and execute the pytest retrieval benchmark. It uses
the existing report-and-quote evidence labels, skips unanswerable cases for
ranking metrics, and prints macro Precision@5, Recall@5 and MRR@5.

### Run

```bash
# FastAPI server
uvicorn src.main:app --reload

# Alternative: Streamlit UI (stop the API first)
streamlit run chat.py
```

### Docker

```bash
docker build -t agribot .
docker run -p 8000:8000 --env-file .env agribot
```

---

## API Usage

### POST `/chat/`

```bash
curl -X POST "http://localhost:8000/chat/" \
  -H "Content-Type: application/json" \
  -d '{"query": "What crops grow well in Ranchi?", "session_id": "user123"}'
```

**Response:**
```json
{
  "response": "In Ranchi, crops such as rice, maize, and pulses are commonly cultivated...",
  "sources": ["Ranchi district receives average annual rainfall of 1400mm..."]
}
```

---

## Evaluation

Run the dense retrieval benchmark with `make eval`. Compare BM25, Qdrant,
hybrid retrieval, and reranking on the current index with
`python -m eval_scripts.compare_retrieval`. To evaluate generated answers,
run `python -m eval_scripts.test_rag` (or add `--limit 3` for a smoke test).

## Known Limitations & Future Work

| Limitation | Planned Fix |
|-----------|-------------|
| Qdrant single-node | Migrate to Pinecone/Weaviate for scale |
| BM25 in-memory | Replace with Elasticsearch for large corpora |
| English only | Add Hindi/regional language support |

---

## Data Source

District-level agricultural data for 24 Jharkhand districts sourced from [DICRA (Data in Climate-Resilient Agriculture)](https://dicra.nabard.org/) — a UNEP initiative providing open agricultural datasets for India.

---

## License

MIT
