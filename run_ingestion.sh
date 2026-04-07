#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${DATA_DIR:-data/bible}
DB_PORT=${DB_PORT:-5433}
DB_HOST=${DB_HOST:-localhost}
DB_NAME=${DB_NAME:-bible_rag}
DB_USER=${DB_USER:-postgres}
DB_PASSWORD=${DB_PASSWORD:-postgres}

CHUNK_EXTRA_ARGS=${CHUNK_EXTRA_ARGS:-}
ENTITY_EXTRA_ARGS=${ENTITY_EXTRA_ARGS:---reset}

function activate_and_run() {
  local env_dir=$1
  shift
  local act=""
  if [ -f "$env_dir/bin/activate" ]; then
    act="$env_dir/bin/activate"
  elif [ -f "$env_dir/Scripts/activate" ]; then
    act="$env_dir/Scripts/activate"
  else
    echo "[run_ingestion] Cannot find activate script in $env_dir" >&2
    exit 1
  fi
  (
    set -euo pipefail
    # shellcheck disable=SC1090
    source "$act"
    "$@"
  )
}

function run_chunks() {
  echo "[run_ingestion] Step 1: chunk + embedding ingestion (.venv)"
  # shellcheck disable=SC2086
  activate_and_run ".venv" \
    python scripts/ingest_chunks.py \
    --data-dir "$DATA_DIR" \
    --db-port "$DB_PORT" \
    $CHUNK_EXTRA_ARGS
}

function run_entities() {
  echo "[run_ingestion] Step 2: entity + alias ingestion (.venv_spacy)"
  # shellcheck disable=SC2086
  activate_and_run ".venv_spacy" \
    python scripts/run_ingest_entities.py \
    --db-port "$DB_PORT" \
    --spacy-model en_core_web_trf \
    --chunk-batch-size 64 \
    --nlp-batch-size 8 \
    $ENTITY_EXTRA_ARGS
}

function rebuild_graph() {
  echo "[run_ingestion] Step 3: rebuilding weighted graph (entity + action edges)"
  activate_and_run ".venv" \
    python scripts/rebuild_entity_graph.py \
    --db-port "$DB_PORT" \
    --db-host "${DB_HOST:-localhost}" \
    --db-name "${DB_NAME:-bible_rag}" \
    --db-user "${DB_USER:-postgres}" \
    --db-password "${DB_PASSWORD:-postgres}"
}

run_chunks
run_entities
rebuild_graph

echo "[run_ingestion] Done. Restart the FastAPI server so it reloads the refreshed graph."
