#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

API_URL="${API_URL:-http://127.0.0.1:8000/ask}"
QUESTIONS_FILE="${QUESTIONS_FILE:-$SCRIPT_DIR/reports/questions.json}"
MARKDOWN_OUT="${MARKDOWN_OUT:-$SCRIPT_DIR/reports/questions_qa.md}"
JSON_OUT="${JSON_OUT:-$SCRIPT_DIR/reports/questions_qa.json}"
TOP_K="${TOP_K:-6}"
TIMEOUT="${TIMEOUT:-60}"

if [ ! -f "$QUESTIONS_FILE" ]; then
  echo "Questions file not found: $QUESTIONS_FILE" >&2
  exit 1
fi

cd "$SCRIPT_DIR"

python scripts/run_batch_questions.py \
  --api-url "$API_URL" \
  --questions "$QUESTIONS_FILE" \
  --output "$MARKDOWN_OUT" \
  --raw-output "$JSON_OUT" \
  --top-k "$TOP_K" \
  --timeout "$TIMEOUT"

echo "Batch QA complete. Markdown: $MARKDOWN_OUT"
echo "Raw JSON: $JSON_OUT"
echo "Evaluation prompt stored in reports/qa_evaluation_prompt.txt"
