#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-gemma3:latest}
PROMPT=${2:-"Say hello"}

cat <<EOF
Testing Ollama model: ${MODEL}
Prompt: ${PROMPT}
EOF

curl -sS -X POST "http://127.0.0.1:11434/api/generate" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${MODEL}\",\"prompt\":\"${PROMPT}\"}"

echo # newline
