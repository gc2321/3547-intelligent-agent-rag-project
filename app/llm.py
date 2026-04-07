"""Utility for calling an LLM (Ollama or fallback)."""

from __future__ import annotations

import logging
from typing import Sequence

import httpx

from .retrieval import RetrievedChunk, build_answer, render_contexts_for_prompt

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        timeout: float,
        max_prompt_chars: int,
        max_answer_chars: int,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_prompt_chars = max_prompt_chars
        self.max_answer_chars = max_answer_chars

    def _build_prompt(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        graph_summary: str | None = None,
        action_summary: str | None = None,
    ) -> str:
        context_block = render_contexts_for_prompt(contexts)
        prompt = (
            "You are a Bible research assistant. Your ONLY source of truth is the context passages "
            "provided below. Do NOT use any outside knowledge or training data about the Bible.\n"
            "Rules:\n"
            "- Answer ONLY from the context passages. Read every passage carefully before answering.\n"
            "- If the answer appears in the text, state it directly and cite the verse in square brackets "
            "(e.g., [Genesis 9:18]).\n"
            "- If none of the passages contain the answer, say exactly: "
            "\"The provided passages do not answer this question.\"\n"
            "- Do NOT invent, paraphrase from memory, or add any information not present in the passages.\n"
            "- Do NOT say 'based on my knowledge' or refer to information outside these passages.\n"
            "\nContext passages:\n"
            f"{context_block}\n\n"
            "Instructions:\n"
            "1. Read all context passages above carefully.\n"
            "2. Answer in 1-3 sentences using only what is stated in those passages.\n"
            "3. Cite every supporting verse in square brackets (e.g., [Genesis 9:18]).\n"
            "4. If the passages do not contain the answer, say so explicitly.\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        # Build auxiliary prefix (graph + action hints).
        # These are trimmed first if the total prompt is too long — the core
        # instruction + context passages must never be truncated.
        aux_parts: list[str] = []
        if graph_summary:
            aux_parts.append(f"Graph insights (nearby entities):\n{graph_summary.strip()}")
        if action_summary:
            aux_parts.append(f"Action insights (directional relations):\n{action_summary.strip()}")

        if aux_parts:
            aux_block = "\n\n".join(aux_parts) + "\n\n"
            # Only include auxiliary context if it fits within the budget.
            # Reserve at minimum 80% of max_prompt_chars for the core prompt.
            core_budget = int(self.max_prompt_chars * 0.80)
            aux_budget = self.max_prompt_chars - min(len(prompt), core_budget)
            if aux_budget > 100:
                if len(aux_block) > aux_budget:
                    aux_block = aux_block[: aux_budget - 3].rstrip() + "...\n\n"
                prompt = aux_block + prompt

        if len(prompt) > self.max_prompt_chars:
            # Hard truncate only as a last resort; trim from end of context block,
            # not from the question/answer lines at the bottom.
            cutoff = self.max_prompt_chars - 1
            prompt = prompt[:cutoff].rstrip() + "..."
        return prompt

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        graph_summary: str | None = None,
        action_summary: str | None = None,
    ) -> tuple[str, list[dict[str, object]], str]:
        fallback_answer, citations = build_answer(
            question,
            contexts,
            max_answer_chars=self.max_answer_chars,
        )
        prompt_used = ""
        if not contexts:
            logger.debug("No contexts retrieved; returning fallback summary")
            return fallback_answer, citations, prompt_used

        if self.provider == "ollama":
            prompt = self._build_prompt(
                question,
                contexts,
                graph_summary=graph_summary,
                action_summary=action_summary,
            )
            prompt_used = prompt
            try:
                answer = self._call_ollama(prompt)
            except Exception as exc:  # pragma: no cover - runtime safeguard
                logger.warning("Ollama call failed, using fallback: %s", exc)
                return fallback_answer, citations, prompt_used
            final_answer = answer.strip()
            if not final_answer:
                logger.debug("Ollama returned empty response; using fallback")
                return fallback_answer, citations, prompt_used
            return final_answer, citations, prompt_used

        logger.debug("LLM provider '%s' not supported, using fallback", self.provider)
        return fallback_answer, citations, prompt_used

    def _call_ollama(self, prompt: str) -> str:
        endpoint = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "temperature": 0,
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(endpoint, json=payload)
            response.raise_for_status()
            data = response.json()
        return data.get("response", "")
