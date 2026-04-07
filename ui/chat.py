"""Gradio chat interface for the Bible GraphRAG FastAPI backend."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Match, Tuple

import gradio as gr
import httpx


API_URL = os.getenv("BIBLE_RAG_API", "http://127.0.0.1:8000/ask")
API_TIMEOUT = float(os.getenv("BIBLE_RAG_API_TIMEOUT", "30"))
STREAM_CHUNK_WORDS = int(os.getenv("BIBLE_RAG_STREAM_WORDS", "18"))
STREAM_DELAY = float(os.getenv("BIBLE_RAG_STREAM_DELAY", "0.05"))

SCROLL_TO_TOP_SCRIPT = """
<script>
(function () {
    const FLAG = "data-scroll-handler";
    function getRoot() {
        const app = document.querySelector("gradio-app");
        if (!app) {
            return null;
        }
        return app.shadowRoot ? app.shadowRoot : app;
    }
    function attachObserver() {
        const root = getRoot();
        if (!root) {
            requestAnimationFrame(attachObserver);
            return;
        }
        const chatbot = root.querySelector("gr-chatbot");
        if (!chatbot) {
            requestAnimationFrame(attachObserver);
            return;
        }
        if (chatbot.hasAttribute(FLAG)) {
            return;
        }
        chatbot.setAttribute(FLAG, "true");
        const observer = new MutationObserver((mutations) => {
            for (const mutation of mutations) {
                if (mutation.addedNodes && mutation.addedNodes.length > 0) {
                    window.scrollTo({ top: 0, behavior: "smooth" });
                    break;
                }
            }
        });
        observer.observe(chatbot, { childList: true, subtree: true });
    }
    window.addEventListener("load", attachObserver);
    attachObserver();
})();
</script>
"""


def _call_api(question: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"question": question}
    with httpx.Client(timeout=API_TIMEOUT) as client:
        response = client.post(API_URL, json=payload)
        response.raise_for_status()
        return response.json()


def _format_answer(answer: str, citations: List[Dict[str, Any]]) -> Tuple[str, str]:
    citation_lookup: Dict[str, str] = {}
    for citation in citations:
        ref = (citation.get("reference") or "").strip()
        if ref:
            citation_lookup.setdefault(ref.lower(), ref)

    ordered_keys: List[str] = []
    ref_indices: Dict[str, int] = {}
    ref_labels: Dict[str, str] = {}

    def _assign_reference(ref: str | None) -> int | None:
        if not ref:
            return None
        clean = ref.strip()
        if not clean:
            return None
        key = clean.lower()
        if key not in ref_indices:
            ref_indices[key] = len(ordered_keys) + 1
            ordered_keys.append(key)
            ref_labels[key] = citation_lookup.get(key, clean)
        return ref_indices[key]

    pattern = re.compile(r"\[([^\[\]]+)\]")

    def _replace(match: Match[str]) -> str:
        idx = _assign_reference(match.group(1))
        return f"<sup>{idx}</sup>" if idx else match.group(0)

    formatted_answer = pattern.sub(_replace, answer)

    if not ordered_keys and citations:
        auto_supers: List[str] = []
        for citation in citations:
            idx = _assign_reference(citation.get("reference"))
            if idx:
                auto_supers.append(f"<sup>{idx}</sup>")
        if auto_supers:
            formatted_answer = formatted_answer.rstrip() + " " + "".join(auto_supers)

    if not ordered_keys:
        return formatted_answer, "References:\nNone"

    references_block_lines = ["References:"]
    for key in ordered_keys:
        label = ref_labels.get(key, key)
        idx = ref_indices[key]
        references_block_lines.append(f"{idx}. {label}")

    reference_block = "\n".join(references_block_lines)
    return formatted_answer, reference_block

ChatMessage = Dict[str, str]


def _prepare_history(data: List[ChatMessage] | None) -> List[ChatMessage]:
    history: List[ChatMessage] = []
    if not data:
        return history
    for item in data:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", ""))
        if role:
            history.append({"role": role, "content": content})
    return history


def respond(
    message: str,
    history: List[ChatMessage] | None,
    prompt_text: str | None,
) -> Generator[tuple[List[ChatMessage], str], None, None]:
    question = message.strip()
    if not question:
        raise gr.Error("Please enter a question.")

    working_history = _prepare_history(history)
    working_history.append({"role": "user", "content": question})
    working_history.append({"role": "assistant", "content": ""})
    assistant_index = len(working_history) - 1
    current_prompt = prompt_text or ""
    yield working_history, current_prompt

    try:
        data = _call_api(question)
    except httpx.HTTPStatusError as exc:
        working_history[assistant_index]["content"] = f"API error ({exc.response.status_code}): {exc.response.text}"
        yield working_history, current_prompt
        return
    except httpx.RequestError as exc:
        working_history[assistant_index]["content"] = f"Failed to reach API: {exc}"
        yield working_history, current_prompt
        return

    answer_text, reference_block = _format_answer(
        data.get("answer", ""),
        data.get("citations", []),
    )
    words = answer_text.split()
    buffer: List[str] = []
    rendered = ""
    for word in words:
        buffer.append(word)
        if len(buffer) >= STREAM_CHUNK_WORDS:
            rendered = (rendered + " " + " ".join(buffer)).strip()
            buffer.clear()
            working_history[assistant_index]["content"] = rendered
            yield working_history, current_prompt
            time.sleep(STREAM_DELAY)
    if buffer:
        rendered = (rendered + " " + " ".join(buffer)).strip()
        working_history[assistant_index]["content"] = rendered
        yield working_history, current_prompt
    elif not rendered:
        rendered = answer_text
        working_history[assistant_index]["content"] = rendered
        yield working_history, current_prompt

    final_text = rendered.strip() or answer_text.strip()
    blocks = [final_text, reference_block]
    final_output = "\n\n".join(block for block in blocks if block.strip())
    working_history[assistant_index]["content"] = final_output
    current_prompt = data.get("prompt_preview") or ""
    yield working_history, current_prompt


def _download_prompt(prompt_text: str | None) -> str:
    prompt = (prompt_text or "").strip()
    if not prompt:
        raise gr.Error("No prompt available yet. Ask a question first.")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_root = Path(__file__).resolve().parents[1]
    file_path = project_root / f"llm_txt_{timestamp}.txt"
    file_path.write_text(prompt, encoding="utf-8")
    return str(file_path)


def _clear_chat() -> tuple[List[ChatMessage], str]:
    return [], ""


def main() -> None:
    description = (
        "Ask questions about the ingested Bible books. "
        "The app queries the vector database, consults the LLM, and streams the answer back with citations."
    )
    with gr.Blocks() as demo:
        gr.HTML(SCROLL_TO_TOP_SCRIPT)
        gr.Markdown(description)
        chatbot = gr.Chatbot(label="Conversation", height=450)
        prompt_state = gr.State("")
        question_box = gr.Textbox(
            placeholder="Who led the Israelites out of Egypt?",
            label="Question",
            autofocus=True,
        )
        with gr.Row():
            submit_btn = gr.Button("Send", variant="primary")
            download_btn = gr.DownloadButton("Download Last Prompt", variant="secondary")
            clear_btn = gr.Button("Clear", variant="secondary")

        submit_btn.click(
            respond,
            inputs=[question_box, chatbot, prompt_state],
            outputs=[chatbot, prompt_state],
        )
        question_box.submit(
            respond,
            inputs=[question_box, chatbot, prompt_state],
            outputs=[chatbot, prompt_state],
        )

        submit_btn.click(lambda: "", None, question_box, queue=False)
        question_box.submit(lambda: "", None, question_box, queue=False)

        clear_btn.click(
            _clear_chat,
            outputs=[chatbot, prompt_state],
            queue=False,
        )

        download_btn.click(
            _download_prompt,
            inputs=[prompt_state],
            outputs=None,
        )

    demo.queue().launch()


if __name__ == "__main__":
    main()
