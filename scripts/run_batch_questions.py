"""Run a batch of benchmark questions against the /ask API endpoint.

Example:

    python scripts/run_batch_questions.py \
        --questions reports/questions.json \
        --output reports/questions_qa.md \
        --raw-output reports/questions_qa.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx


def load_questions(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Question file must contain a JSON array of strings")
    questions: list[str] = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Question #{idx} is not a non-empty string")
        questions.append(item.strip())
    return questions


def call_api(client: httpx.Client, api_url: str, question: str, top_k: int) -> dict[str, Any]:
    payload = {"question": question, "top_k": top_k}
    response = client.post(api_url, json=payload)
    response.raise_for_status()
    return response.json()


def write_markdown(
    output_path: Path,
    results: list[dict[str, Any]],
    evaluation_prompt: str | None = None,
) -> None:
    lines: list[str] = []
    if evaluation_prompt:
        lines.append("```")
        lines.append(evaluation_prompt.strip())
        lines.append("```")
        lines.append("")
    lines.append("# Batch QA Results")
    lines.append("")
    lines.append(f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}")
    lines.append("")
    for idx, item in enumerate(results, start=1):
        question = item["question"]
        answer = item.get("answer", "")
        lines.append(f"## {idx}. {question}")
        lines.append("")
        lines.append("**Answer**")
        lines.append("")
        lines.append(answer.strip() or "(empty answer)")
        lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_json(output_path: Path, results: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "items": results,
    }
    output_path.write_text(json.dumps(blob, indent=2), encoding="utf-8")


def run_batch(
    *,
    api_url: str,
    questions_path: Path,
    output_path: Path,
    raw_output_path: Path | None,
    top_k: int,
    timeout: float,
    evaluation_prompt_path: Path | None,
) -> None:
    questions = load_questions(questions_path)
    results: list[dict[str, Any]] = []
    evaluation_prompt: str | None = None
    if evaluation_prompt_path and evaluation_prompt_path.exists():
        evaluation_prompt = evaluation_prompt_path.read_text(encoding="utf-8")
    with httpx.Client(timeout=timeout) as client:
        for idx, question in enumerate(questions, start=1):
            print(f"[{idx}/{len(questions)}] Question: {question}")
            try:
                answer_payload = call_api(client, api_url, question, top_k)
            except Exception as exc:
                print(f"  ! Request failed: {exc}")
                results.append({
                    "question": question,
                    "error": str(exc),
                })
                continue
            results.append({
                "question": question,
                "answer": answer_payload.get("answer", ""),
                "citations": answer_payload.get("citations", []),
                "contexts": answer_payload.get("contexts", []),
                "graph_summary": answer_payload.get("graph_summary"),
                "action_summary": answer_payload.get("action_summary"),
                "prompt_preview": answer_payload.get("prompt_preview", ""),
            })
    write_markdown(output_path, results, evaluation_prompt=evaluation_prompt)
    if raw_output_path:
        write_json(raw_output_path, results)
    print(f"Saved markdown to {output_path}")
    if raw_output_path:
        print(f"Saved raw JSON to {raw_output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run benchmark questions against the /ask endpoint")
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000/ask",
        help="FastAPI /ask endpoint URL",
    )
    parser.add_argument(
        "--questions",
        default="reports/questions.json",
        type=Path,
        help="Path to JSON array of questions",
    )
    parser.add_argument(
        "--output",
        default="reports/questions_qa.md",
        type=Path,
        help="Markdown file where results are stored",
    )
    parser.add_argument(
        "--raw-output",
        dest="raw_output",
        default="reports/questions_qa.json",
        type=Path,
        help="Optional JSON file with structured results",
    )
    parser.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=6,
        help="top_k value passed to the /ask endpoint",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Skip writing the JSON payload",
    )
    parser.add_argument(
        "--evaluation-prompt",
        dest="evaluation_prompt",
        type=Path,
        default=Path("reports/qa_evaluation_prompt.txt"),
        help="Path to the evaluation prompt text to append to the markdown",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raw_output_path = None if args.no_raw else args.raw_output
    run_batch(
        api_url=args.api_url,
        questions_path=args.questions,
        output_path=args.output,
        raw_output_path=raw_output_path,
        top_k=args.top_k,
        timeout=args.timeout,
        evaluation_prompt_path=args.evaluation_prompt,
    )


if __name__ == "__main__":
    main()
