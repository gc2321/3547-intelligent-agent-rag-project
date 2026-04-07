#!/usr/bin/env bash
set -euo pipefail

if [ -d ".venv" ]; then
  if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
  elif [ -f ".venv/Scripts/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/Scripts/activate
  fi
fi

export LLM_PROVIDER=${LLM_PROVIDER:-ollama}
export LLM_MODEL=${LLM_MODEL:-gemma3:latest}

exec uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload "$@"
