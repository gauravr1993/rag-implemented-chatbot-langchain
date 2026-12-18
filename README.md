# Agribot — agricultural question answering for Jharkhand

Agribot answers questions about district reports and cites the passages behind each answer. It uses local retrieval and a Groq-hosted language model. The development corpus covers 24 districts.

**Start here** — [Setup](#getting-started) · [Local deployment](#docker-compose-deployment) · [Benchmark results](#evaluation) · [Interview walkthrough](#interview-walkthrough)

## Architecture

```mermaid
flowchart TD
    Files[District reports] --> Ingest[make ingest]
    Ingest <--> Manifest[SQLite manifest]
    Ingest --> Q[Local Qdrant]
    Q -->|Load chunks at startup| BM[In-memory BM25]
    User[CLI, FastAPI or Streamlit] --> Dense[Query embedding]
    Dense --> Q
    User --> BM
    Q -->|20 nearest| MMR[MMR selects 10]
    MMR -->|Weight 0.7| Fusion[Weighted reciprocal rank fusion]
    BM -->|5 results, weight 0.3| Fusion
    Fusion --> Rank[Cross-encoder selects 5]
    Rank --> LLM[Groq GPT-OSS 120B]
    LLM --> Answer[Cited answer or abstention]
```

### Design decisions

- **Ingestion.** A UUID derived from each relative path identifies a report. SHA-256 detects content changes. Each sync scans the files and embeds only new or changed reports. Removing a path deletes its chunks. Two different paths with identical text still have distinct IDs.
- **Chunking.** Split by section, then split long sections at 600 characters with 50 characters of overlap. Prefix each passage with district and section so they survive retrieval.
- **Retrieval.** BM25 rewards matching terms such as district names. Dense retrieval handles paraphrases. The default uses maximal marginal relevance (MMR) with lambda 0.7 to balance similarity and diversity. Fusion combines rank positions across branches. The cross-encoder scores each query–passage pair before generation.
- **Generation.** The prompt requests a source for each factual claim and asks the model to identify missing evidence. A historical land surface temperature trend cannot establish tomorrow’s weather.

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
│   ├── pipeline.py          # Warms encoder and traces query stages
│   ├── vector_store.py      # Local Qdrant store and dense retrieval
│   ├── ingest.py            # Incremental report synchronization
│   ├── manifest.py          # SQLite manifest and path-based UUIDs
│   ├── generate_answer.py   # Prompt and source formatting
│   ├── reliability.py       # Groq retries and quota handling
│   ├── evaluation_audit.py  # Upload and retry evaluation reports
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
├── compose.yaml             # Local API deployment
├── Dockerfile
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- Python 3.12 and Make
- Groq API key (free tier works)
- Optional Supabase project for feedback and audit history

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

For a clean checkout, run `make ci` after installing dependencies. It exercises the retrieval stack on temporary synthetic reports without credentials. The district reports and local index are excluded from Git. For the live app, place UTF-8 district reports such as `Dhanbad.txt` under `data/dicra/`, configure Groq and run `make ingest`. The real benchmark requires the matching report snapshot.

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

### Docker Compose deployment

Start Docker Desktop and set `GROQ_API_KEY` in the project .env file. Prepare
the local index with `make ingest` if needed. Stop other processes using the
same Qdrant directory. Compose binds the API to localhost and persists the
model cache in a named volume. The first start downloads both models.

```bash
docker compose up --build -d --wait
curl -f http://127.0.0.1:8000/health
curl -f http://127.0.0.1:8000/chat/ -H 'Content-Type: application/json' -d '{"query":"What is the temperature trend in Dhanbad?"}'
```

Open http://127.0.0.1:8000/docs for the interactive API. The readiness check
verifies pipeline initialization without contacting Groq. Inspect startup with
`docker compose logs api`. For report updates run `docker compose down`, then
`make ingest`, then `docker compose up -d --wait`. The host index and model
volume survive shutdown.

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

### Retrieval on 67 questions

Each label identifies a report and an evidence span. Matching uses the path-derived document ID and whitespace-normalized text so chunk boundaries can change. Hit@5 counts questions with any match. Recall@5 measures coverage of labeled evidence. MRR@5 rewards an earlier first match.

| Configuration | Hit@5 | P@1 | P@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| Dense, MMR from 20 | .537 | .269 | .107 | .515 | .367 |
| Hybrid, MMR from 20 | .567 | .209 | .113 | .545 | .347 |
| Hybrid + reranker, MMR from 20 (app default) | .731 | .552 | .146 | .701 | .627 |
| Hybrid + reranker, cosine top 10 (experiment) | .761 | .582 | .152 | .731 | .657 |

The reranked results contained labeled evidence on 49 of 67 questions in the default configuration. The cosine experiment hit 51 of 67. These are results from one benchmark, where many questions have a single labeled passage. One matching passage in five gives precision 0.20 even when it answers the question completely.

```bash
make eval
python -m eval_scripts.compare_retrieval --dataset eval_scripts/retrieval_benchmark_2.json --dense-mode mmr20
python -m eval_scripts.compare_retrieval --dataset eval_scripts/retrieval_benchmark_2.json --dense-mode cosine10
```

### Generation on 67 matched questions

Both prompts received identical passages in identical order. The revised prompt requires explicit support for mechanisms and recommendations and allows partial answers when only some evidence is available.

| Metric | Earlier prompt | Revised prompt |
|---|---:|---:|
| Mean faithfulness | .817 (63 scored) | .854 (62 scored) |
| Mean answer correctness | .769 | .836 |
| Mean answer relevance | 1.000 | 1.000 |
| Valid citation IDs | 62/67 | 62/67 |
| Abstentions | 4 | 5 |

On the 62 answers scored for faithfulness in both runs, the gain was **2.45 percentage points**. The extra abstention concerned Dumka leaf area index. The retrieved Dumka passage discussed other indicators. The judge scores correctness against references and proposes evidence quotes for factual claims. Code checks quotes against the cited passages. A matching quote can still be misinterpreted, so individual claims warrant review.

```bash
python -m eval_scripts.test_rag --limit 5 --judge
python -m eval_scripts.test_rag --judge
```

The judge consumes additional Groq quota. Resume an interrupted run with `--resume PATH_TO_REPORT` using the same prompt, corpus, model and settings. Start a fresh report for each prompt experiment. The generation runner’s semantic reference matches use a different relevance criterion from the labeled retrieval benchmark.

## Interview walkthrough

**Thirty-second introduction.** “I built a RAG assistant for Jharkhand district reports. I evaluated two questions separately. Did retrieval find the relevant passage, and did the answer stay within that evidence? On 67 questions, reranking raised hybrid Hit@5 from 56.7% to 73.1%. With the retrieved context held fixed, a stricter prompt improved mean judged correctness from 76.9% to 83.6%.”

### Three-minute demo

1. **Show the system is ready.** With Compose running, open [Swagger UI](http://127.0.0.1:8000/docs) and run `GET /health`. Explain that startup warms the encoder and loads BM25. Ingestion runs separately.
2. **Trace a successful answer.** Send “What is the temperature trend in Dhanbad?” to `POST /chat/`. Open its LangSmith trace if enabled. In the recorded example, the cooling passage moved from hybrid rank 2 to final rank 1 among 14 candidates. Check the negative LST score in Source 1. Rankings can vary by index.
3. **Test missing evidence.** Ask “What will Dhanbad’s rainfall be at noon tomorrow?” Check whether the answer declines to forecast. If it guesses, inspect the passages and identify the unsupported claim.
4. **Show the release check.** Open the GitHub Actions regression job. Explain why synthetic reports make CI reproducible and why the real 67-question evaluation is run separately.

### Questions to rehearse

**How do you diagnose a bad answer?** Check whether the answer-bearing passage entered the candidate set, survived reranking and reached the prompt. If the model had the evidence, compare each claim and citation against it. If only the evaluation failed, inspect the judge’s quote.

**What changed after tracing?** A cold request took 9.71 seconds. After moving encoder warm-up to startup, three observed requests took 3–4 seconds each. In a 3.08-second trace, embedding took 1.24 seconds and generation 1.54 seconds. These are individual observations. A production latency claim needs repeated measurements under concurrent load.

**How would you scale to 100,000 reports?** Measure index size, update frequency and p95 latency under load. Local Qdrant locks its directory and BM25 lives in each process. Move to a shared vector service and a versioned lexical index. Build a new index version, validate it, switch readers together and retain the previous version for rollback. Benchmark approximate search against exact retrieval before changing the index.

**What would you improve in evaluation?** Independently label a held-out sample, especially refusals and open-ended questions. The same model generates and judges responses. Track answer coverage alongside faithfulness so abstentions cannot hide regressions.

### Résumé bullets

- Built an agricultural RAG API with incremental Qdrant indexing, BM25 fusion and cross-encoder reranking, improving hybrid Hit@5 from 56.7% to 73.1% on 67 questions.
- Developed a resumable evaluation pipeline with claim-level evidence checks and Supabase reporting. Improved mean judged correctness by 6.7 percentage points with a revised prompt on matched contexts.
- Containerized FastAPI with Docker Compose and automated retrieval quality checks in GitHub Actions using isolated Qdrant and SQLite storage.

For deeper case studies, see the [retrieval interview guide](docs/retrieval-evaluation-interview-guide.docx) and [generation interview guide](docs/generation-evaluation-interview-guide.docx).

## Data Source

District-level agricultural data for 24 Jharkhand districts sourced from [DICRA (Data in Climate-Resilient Agriculture)](https://dicra.nabard.org/).

---

## Operations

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

## License

MIT
