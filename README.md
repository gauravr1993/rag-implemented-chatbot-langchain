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

Run `make ingest` before first startup and after changing the reports. Restart the
API or UI afterward to rebuild its in-memory BM25 index. Serving and evaluation
open the prepared Qdrant index without synchronizing the source directory.

Run `make eval` to execute the pytest retrieval benchmark against the current index. It uses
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
docker run -p 8000:8000 --env-file .env -v "$PWD/qdrant_data:/app/qdrant_data" agribot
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

### Provider failures

The synchronous Groq client uses a 15-second network timeout per operation. It
tries each model call up to three times, including the original attempt. Connection
errors, timeouts and HTTP 408, 429, 500, 502, 503 and 504 qualify for retries.
The first retry waits 0.25–0.5 seconds and the second waits 0.5–1 second.
A longer Retry-After takes precedence up to five seconds. Longer waits and
recognized daily quota errors return immediately. Total request time can exceed
15 seconds. The judge has a separate retry for invalid structured output.

The chat API returns JSON with a `detail` message. HTTP 429 indicates provider
throttling, 504 a timeout, 503 temporary unavailability, 502 another upstream
failure and 500 an internal error. Check Retry-After when present. Invalid input
returns 422. Run `python -m pytest tests/test_reliability.py -q` for offline checks.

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

### Optional LangSmith tracing

Set these values in the project .env file and restart the process.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_private_key
LANGSMITH_PROJECT=agribot
```

Tracing sends questions, retrieved report text, prompts and answers to LangSmith.
Enable it only for data you can share. Set LANGSMITH_TRACING=false and restart
to disable it. The setting also applies to LangChain calls in evaluation scripts.

Open the agribot project and select an **Agribot query** run. Compare the ordered
outputs of **Hybrid retrieval** and **Rerank candidates**. Open **Generate grounded
answer** and its chat model child to inspect the prompt, response and provider
token usage. Each stage records its own duration and exceptions. Pipeline timing
excludes model initialization and HTTP transport.

### Trace a single answer

Run this command from the project root. It writes one local JSON trace with hybrid candidate
ranks, chunk metadata, final reranker ranks, numbered generator passages, the answer and
elapsed milliseconds for retrieval, reranking, generation and the full query.
The token_usage field groups provider counts by model and is empty when usage is unavailable. Match an answer citation
such as `[Source 2]` to source ID 2 and final rank 2.

```sh
python main.py "What is the temperature trend in Dhanbad?" --trace eval_scripts/results/dhanbad_trace.json
```

### Supabase evaluation history

Run `sql/evaluation_audit.sql` once in the Supabase SQL Editor after creating the ingestion
audit tables. It uses the existing ingestion tables' role grants for upserts. If those
tables use custom RLS policies with a publishable key, add equivalent policies to the
evaluation tables or use the audit service-role credential on the backend.

The retrieval benchmark, the dense retrieval pytest and the generation evaluation CLI
save their local reports first. They then upsert one row per report in `evaluation_runs`
and one row per attempted question in `evaluation_events`. JSONB metrics preserve
per-mode retrieval scores and generation judge scores, including nulls and coverage
counts. Unattempted questions are counted in the generation summary. Full passages
and answers stay in the local reports. Each resumed report is a separate snapshot.

Pending uploads retry after the next successful upload in the same results directory.
To backfill a saved report or retry a pending upload, pass its original file to
`python -m src.evaluation_audit`. Repeating an upload with the same filename updates
the same run and case IDs. For example, to store the completed 67-question experiment:

```sh
python -m src.evaluation_audit eval_scripts/results/rag_20261214T051624.269072Z_xekrtnzf.jsonl
```

```sql
select recorded_at, report, metrics->>'mean_faithfulness' as faithfulness,
       metrics->>'mean_answer_correctness' as correctness
from public.evaluation_runs where kind = 'generation' order by recorded_at desc;
```

### Continuous integration and delivery

Run `make ci` with Python 3.12. The first run downloads the embedding and
cross-encoder models. The suite uses temporary Qdrant and SQLite storage,
mocked provider calls and disabled remote tracing. It requires no API keys.

The hybrid retrieval check uses 12 synthetic reports and the 15 labeled
questions from the small benchmark. These scores describe the CI fixture only.

| Metric | Initial local result | Minimum |
|---|---:|---:|
| Precision@5 | 0.253 | 0.23 |
| Recall@5 | 1.000 | 0.95 |
| MRR@5 | 1.000 | 0.90 |

The check fails if any score falls below its minimum or the labeled question
count changes. Review evidence and rankings before revising these limits.
Generation checks exercise prompt assembly, citation validation, abstentions,
judge parsing and evidence matching with fixed inputs. Use the full local
evaluation with `--judge` to measure generated answer quality on the real corpus.

GitHub Actions builds the Docker image and runs the suite inside it on pull
requests, pushes to main, manual runs and version tags. Download the test-results
artifact for the JUnit report. Pushing a version tag such as `v1.0.0` after
enabling GitHub Packages write access publishes the tested image to
`ghcr.io/<owner>/<repository>:v1.0.0`. The release job requires a passing
regression job. Provide the prepared index and credentials at runtime.
