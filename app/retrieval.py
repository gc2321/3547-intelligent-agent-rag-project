"""Database retrieval helpers for Bible GraphRAG."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
from typing import Iterable, Sequence, TYPE_CHECKING, Optional

from psycopg import rows
from psycopg_pool import ConnectionPool

if TYPE_CHECKING:  # pragma: no cover - import for type hints only
    from .entity_graph import EntityGraphSnapshot


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: int
    book: str
    chapter: int
    verses: str
    content: str
    distance: float
    similarity: float
    entities: list[str]
    canonical_entities: list[str]

    @property
    def reference(self) -> str:
        return f"{self.book} {self.chapter}:{self.verses}"


def format_pgvector(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in values) + "]"


def compact_text(text: str) -> str:
    """Collapse whitespace to single spaces and strip."""

    return re.sub(r"\s+", " ", text or "").strip()


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    trimmed = text[: max_chars - 1].rstrip()
    # avoid cutting mid-word if possible
    last_space = trimmed.rfind(" ")
    if last_space > max_chars * 0.6:
        trimmed = trimmed[:last_space]
    return trimmed + "..."


RETRIEVAL_SQL = """
WITH ranked AS (
    SELECT
        id,
        book,
        chapter,
        verses,
        content,
        (embedding <=> %s::vector) AS distance
    FROM bible_chunks
    ORDER BY distance
    LIMIT %s
)
SELECT
    r.id,
    r.book,
    r.chapter,
    r.verses,
    r.content,
    r.distance,
     COALESCE(
         array_remove(array_agg(DISTINCT be.subject), NULL),
         ARRAY[]::text[]
     ) AS entities,
     COALESCE(
         array_remove(array_agg(DISTINCT be.subject_canonical), NULL),
         ARRAY[]::text[]
     ) AS entity_canonicals
FROM ranked r
LEFT JOIN chunk_entities ce ON ce.chunk_id = r.id
LEFT JOIN bible_entities be ON be.id = ce.entity_id
GROUP BY r.id, r.book, r.chapter, r.verses, r.content, r.distance
ORDER BY r.distance;
"""


STOP_WORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "who",
    "what",
    "is",
    "was",
    "to",
    "in",
    "out",
    "for",
    "from",
    "did",
    "do",
    "does",
    "about",
    "tell",
    "me",
    "that",
    "which",
    "how",
    "led",
    "lead",
    "led",
}

CANONICAL_KEYWORDS = {
    # places / peoples
    "egypt",
    "egyptians",
    "canaan",
    "israel",
    "israelites",
    "midian",
    "sinai",
    # major figures — Genesis
    "adam",
    "eve",
    "noah",
    "shem",
    "ham",
    "japheth",
    "abraham",
    "isaac",
    "jacob",
    "joseph",
    "lot",
    "sarah",
    "rebekah",
    "rachel",
    "leah",
    # major figures — Exodus
    "moses",
    "aaron",
    "pharaoh",
    "miriam",
    "jethro",
}


def _normalize_keyword(token: str) -> str:
    token = token.lower()
    if not token or token in STOP_WORDS:
        return ""
    best = token
    best_score = 0.0
    for canonical in CANONICAL_KEYWORDS:
        score = difflib.SequenceMatcher(None, token, canonical).ratio()
        if score > best_score and score >= 0.8:
            best = canonical
            best_score = score
    return best


def _extract_keywords(text: str) -> set[str]:
    candidates = re.findall(r"[A-Za-z]+", text)
    keywords = {_normalize_keyword(token) for token in candidates}
    return {kw for kw in keywords if kw}


def _keyword_score(chunk: RetrievedChunk, keywords: set[str]) -> int:
    if not keywords:
        return 0
    haystack = f"{chunk.book.lower()} {chunk.content.lower()}"
    score = 0
    for keyword in keywords:
        if keyword in haystack:
            score += 1
    return score


def search_chunks(
    pool: ConnectionPool,
    query_vector: Sequence[float],
    *,
    top_k: int,
    min_similarity: float,
    snippet_chars: int,
    question: str,
    graph_snapshot: Optional["EntityGraphSnapshot"] = None,
) -> list[RetrievedChunk]:
    vector_literal = format_pgvector(query_vector)
    with pool.connection() as conn:
        with conn.cursor(row_factory=rows.dict_row) as cur:
            cur.execute(RETRIEVAL_SQL, (vector_literal, top_k))
            records = cur.fetchall()

    chunks: list[RetrievedChunk] = []
    keywords = _extract_keywords(question)
    for record in records:
        distance = float(record["distance"])
        similarity = max(0.0, 1.0 - distance)
        if similarity < min_similarity:
            continue
        text = truncate_text(compact_text(record["content"]), snippet_chars)
        entities = [entity for entity in (record.get("entities") or []) if entity]
        canonical_entities = [
            str(entity).lower()
            for entity in (record.get("entity_canonicals") or [])
            if entity
        ]
        chunks.append(
            RetrievedChunk(
                chunk_id=int(record["id"]),
                book=str(record["book"]),
                chapter=int(record["chapter"]),
                verses=str(record["verses"]),
                content=text,
                distance=distance,
                similarity=similarity,
                entities=entities,
                canonical_entities=canonical_entities,
            )
        )
    if chunks:
        keyword_scores = {chunk.chunk_id: _keyword_score(chunk, keywords) for chunk in chunks}
        graph_scores: dict[int, float] = {}
        if graph_snapshot:
            for chunk in chunks:
                boost = sum(
                    graph_snapshot.score_for(name) for name in chunk.canonical_entities
                )
                if boost:
                    graph_scores[chunk.chunk_id] = boost
        chunks.sort(
            key=lambda chunk: (
                graph_scores.get(chunk.chunk_id, 0.0),
                keyword_scores.get(chunk.chunk_id, 0),
                chunk.similarity,
            ),
            reverse=True,
        )
    return chunks


def build_answer(
    question: str,
    contexts: Sequence[RetrievedChunk],
    *,
    max_answer_chars: int,
) -> tuple[str, list[dict[str, object]]]:
    if not contexts:
        return (
            "I couldn't find a relevant passage in the ingested books yet. Try rephrasing or ingest more text.",
            [],
        )

    lines: list[str] = []
    for chunk in contexts:
        lines.append(f"{chunk.reference} — {chunk.content}")
    answer_body = "\n\n".join(lines)
    if len(answer_body) > max_answer_chars:
        answer_body = answer_body[: max_answer_chars - 1].rstrip() + "..."

    answer = f"Here is what I found for \"{question}\":\n\n{answer_body}"

    citations = [
        {
            "chunk_id": chunk.chunk_id,
            "reference": chunk.reference,
            "similarity": round(chunk.similarity, 4),
        }
        for chunk in contexts
    ]
    return answer, citations


def render_contexts_for_prompt(contexts: Sequence[RetrievedChunk]) -> str:
    lines: list[str] = []
    for idx, chunk in enumerate(contexts, start=1):
        entities = ", ".join(chunk.entities) if chunk.entities else "(no entities)"
        lines.append(
            f"[{idx}] reference={chunk.reference} | similarity={chunk.similarity:.3f} | entities={entities}\n"
            f"{chunk.content}"
        )
    return "\n\n".join(lines)
