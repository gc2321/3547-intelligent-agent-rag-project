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

exec python ui/chat.py "$@"
