# Bible GraphRAG – Quick Setup

Minimal instructions to stand up the ingestion pipeline and UI after cloning.

> Run Python commands in Windows PowerShell from the repo root. Helper `.sh` scripts expect Git Bash/WSL (or any POSIX shell).

## Overview

- Ingest cleaned Bible texts into Postgres + pgvector, generating chunk embeddings, canonical entities, and action triples.
- Rebuild a weighted entity graph (action triples come from the ingestion step) that powers retrieval boosts and explainability blocks.
- Serve questions through a FastAPI backend and a Gradio chat UI (with helper scripts for each).

## Architecture at a Glance

```
data/bible/*.txt --> ingest_chunks.py -----> bible_chunks (pgvector)
                      |                        |
                      v                        v
               run_ingest_entities.py --> entity tables + action triples
                      |                        |
                      v                        v
               rebuild_entity_graph.py --> entity_edges (weighted)
                      |
                      v
FastAPI (app.main) <---> Postgres (via psycopg) <---> Gradio UI (ui/chat.py)
```

| Component | Responsibility | Outputs |
| --- | --- | --- |
| `scripts/ingest_chunks.py` | Tokenizes text, builds embeddings, stores chunk metadata. | `bible_chunks` (includes embeddings) |
| `scripts/run_ingest_entities.py` | Runs spaCy NER + relation extraction, links chunks to canonical entities. | `bible_entities`, `entity_aliases`, `chunk_entities`, `entity_relations` |
| `scripts/rebuild_entity_graph.py` | Aggregates co-occurrence stats into the weighted entity graph and refreshes chunk-frequency counts. | `entity_edges`, updated `bible_entities.chunk_frequency` |
| `app/main.py` | FastAPI server exposing `/ask`, orchestrates retrieval, graph insights, LLM calls. | Streamed answers + graph context |
| `ui/chat.py` | Gradio UI that hits the API, renders citations and graph panels. | Browser chat interface |

## Prerequisites

- Windows PowerShell (recommended) or any shell that can execute the provided scripts.
- Python 3.12 with `venv` support.
- Docker Desktop with Docker Compose for the Postgres/pgvector service (listens on `localhost:5433`).
- Local Ollama serving a Gemma/Gemma-compatible model, or override the LLM env vars when running the API.
- Adequate disk space for `data/` and the Docker volume (`pgdata/`).

## Workflow at a Glance

1. Clone the repo and create the base `.venv`.
2. Launch Postgres/pgvector via Docker Compose.
3. Drop cleaned `.txt` books into `data/`.
4. Ingest chunk embeddings into the database.
5. Create a dedicated spaCy virtualenv.
6. Run entity + action ingestion with that env.
7. Rebuild the weighted entity graph (auto-run during ingestion, manual command available).
8. Inspect table counts to ensure the pipeline succeeded.
9. Start the FastAPI backend and the Gradio chat UI (either manually or via helper scripts).

---

## Step-by-step Setup

### Step 1: Clone & Python env

```powershell
git clone <repo> bible-graphrag
cd bible-graphrag
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Postgres (pgvector)

```powershell
docker compose up -d postgres        # listens on localhost:5433
```

### Step 3: Data drop

Place cleaned `.txt` books under `data/` (or `data/bible/`). Example naming: `1_genesis.txt`, `2_exodus.txt`.

### Step 4: Chunk ingestion (embeddings)

```powershell
.\.venv\Scripts\python.exe scripts/ingest_chunks.py --data-dir data/bible --db-port 5433
```

Flags: defaults are `--chunk-tokens 120`, `--overlap-ratio 0.25`, `--reset-book True`, plus options like `--model-name` or `--batch-size` as needed.

### Step 5: spaCy env for entity ingestion

spaCy 3.7 pins `typer<0.10`, so use a dedicated virtualenv:

```powershell
py -3.12 -m venv .venv_spacy
.\.venv_spacy\Scripts\python -m pip install --upgrade pip
.\.venv_spacy\Scripts\python -m pip install spacy==3.7.4 spacy-transformers==1.3.4 \
    torch==2.10.0 psycopg[binary]==3.3.3 typer==0.9.0
.\.venv_spacy\Scripts\python -m spacy download en_core_web_trf-3.7.3
```

### Step 6: Entity ingestion (NER + triples)

```powershell
.\.venv_spacy\Scripts\python.exe scripts/run_ingest_entities.py \
    --db-port 5433 \
    --spacy-model en_core_web_trf \
    --chunk-batch-size 64 \
    --nlp-batch-size 8
```

Add `--book Genesis` or `--limit 100` to scope runs.

This single command now:

1. Upserts canonical entities/aliases (`bible_entities`, `entity_aliases`).
2. Links chunks to entities via `chunk_entities` and bumps `bible_entities.chunk_frequency` for each mention.
3. Extracts normalized subject→verb→object triples (with passive-to-active flipping) into `entity_relations` so the action graph has fresh data.

### Step 7: Build weighted entity graph

`run_ingestion.sh` finishes by executing `scripts/rebuild_entity_graph.py`, so every ingestion pass automatically recomputes entity proximity weights and refreshes chunk-frequency stats. Action triples are produced during Step 6; the rebuild step does not modify them. After the script finishes, restart the FastAPI server so it reloads the new graph data.

If you need to rerun the rebuild step manually:

```powershell
.\.venv\Scripts\python.exe scripts/rebuild_entity_graph.py --db-port 5433
```

### Step 8: Inspect counts

```powershell
docker exec -it bible-postgres psql -U postgres -d bible_rag \
  -c "SELECT COUNT(*) FROM bible_chunks;" \
  -c "SELECT COUNT(*) FROM bible_entities;"
```

## Operational Notes

- `.venv` powers FastAPI/Gradio; `.venv_spacy` is reserved for spaCy ingestion.
- Keep Docker running while ingesting or serving; shut down via `docker compose down` when done.
- Commit `data/` if you want versioned sources; `pgdata/` stays ignored so the DB volume persists locally.

## Running Services

### FastAPI GraphRAG Service

Once `bible_chunks` and `bible_entities` contain data, start the backend:

```powershell
.\.venv\Scripts\activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Or use the helper script (auto-activates `.venv` and defaults to Gemma via Ollama):

```bash
./run_api.sh
```

Environment knobs (defaults in code):

| Variable | Description |
| --- | --- |
| `DATABASE_URL` | Optional full psycopg conninfo. If empty, the individual `DB_*` vars are used. |
| `LLM_PROVIDER` | `ollama` (calls local Ollama) or anything else for fallback summaries. |
| `LLM_MODEL` | Ollama model name, e.g., `llama3`. |
| `EMBEDDING_MODEL` | SentenceTransformer ID, default `sentence-transformers/all-MiniLM-L6-v2`. |
| `DEFAULT_TOP_K` | How many chunks to retrieve per question (default 6). |
| `ENTITY_SEED_LIMIT` | Max entity aliases to seed the graph expansion (default 3). |
| `ENTITY_NEIGHBOR_LIMIT` | Max neighbors kept per seed when building the graph (default 5). |
| `ENTITY_HUB_RATIO` | Drop entities that appear in more than this fraction of chunks (default 0.20). |
| `ENTITY_MIN_EDGE_WEIGHT` | Minimum co-occurrence count for an edge to be considered (default 2). |
| `ACTION_NEIGHBOR_LIMIT` | Max action edges (per direction) to surface per seed (default 4). |
| `ACTION_MIN_WEIGHT` | Minimum action co-occurrence count to report (default 2). |
| `ACTION_SUMMARY_LIMIT` | How many seed rows to summarize in the prompt (default 3). |

If running the script, override by prefixing: `LLM_MODEL=qwen3 ./run_api.sh`.

Make sure Docker Postgres is running and that `ollama serve` is up (or set `LLM_PROVIDER` to a dummy value to use the built-in summary fallback).

The backend boosts retrieval with a weighted entity graph: canonicalized aliases feed into `entity_edges`, high-weight neighbors are favored during reranking, and the prompt receives a compact "Graph Insights" block. Rebuild the graph after each ingestion run so those weights stay fresh.

### Gradio Chat UI

Launch the UI in another shell to talk to the API:

```powershell
.\.venv\Scripts\activate
python ui/chat.py
```

Or use the helper script (auto-detects `.venv` on macOS/Linux/Windows and forwards extra CLI args to the chat app):

```bash
./run_ui.sh
```

Optional vars: set `BIBLE_RAG_API` if the FastAPI server lives on a different host or port, and `BIBLE_RAG_API_TIMEOUT` to tune request timeouts.

The chat box calls `/ask`, streams the answer, and shows a references section sourced from the backend citations—no extra retrieval or graph metadata is rendered, keeping responses compact.

## Batch QA Benchmark

Run the canned Genesis/Exodus question set to collect answers for external grading:

```powershell
./run_batch_questions.sh
```

- Requires the FastAPI server, Postgres, and Ollama to be running locally.
- Questions live in `reports/questions.json` (override by exporting `QUESTIONS_FILE`).
- Outputs: `reports/questions_qa.md` (human-readable answer-only transcript) and `reports/questions_qa.json` (structured), unless overridden via env vars like `MARKDOWN_OUT` or `JSON_OUT`.
- Use the evaluation rubric in `reports/qa_evaluation_prompt.txt` when pasting each Q/A pair into ChatGPT or Perplexity; both systems should return a 0–100 score plus rationale per the prompt instructions.
