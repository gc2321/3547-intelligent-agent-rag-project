"""Entity graph helpers for question-aware retrieval and prompt hints."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import math
import re
from typing import Sequence

from psycopg import rows
from psycopg_pool import ConnectionPool


TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z'\-]+")
MIN_FUZZY_SCORE = 0.82


@dataclass(slots=True)
class EntitySeed:
    entity_id: int
    subject: str
    canonical: str


@dataclass(slots=True)
class EntityNeighbor:
    entity_id: int
    subject: str
    canonical: str
    relation: str
    object: str
    parent: str | None
    weight: int
    score: float
    root_subject: str


@dataclass(slots=True)
class EntityGraphSnapshot:
    seeds: list[EntitySeed]
    neighbors: list[EntityNeighbor]
    boost_map: dict[str, float]
    neighbor_map: dict[str, list[EntityNeighbor]]

    def has_graph(self) -> bool:
        return bool(self.neighbors)

    def boost_names(self) -> set[str]:
        return set(self.boost_map)

    def score_for(self, canonical: str) -> float:
        return self.boost_map.get(canonical.lower(), 0.0)


@dataclass(slots=True)
class EntityIndexEntry:
    alias: str
    entity_id: int
    canonical: str
    subject: str


class EntityIndex:
    """In-memory helper for fuzzy matching question text to stored entities."""

    def __init__(self, entries: Sequence[EntityIndexEntry]):
        self._entries = list(entries)
        self._canonical_index: dict[str, EntityIndexEntry] = {}
        for entry in self._entries:
            canonical = entry.canonical.lower()
            if canonical not in self._canonical_index:
                self._canonical_index[canonical] = entry

    @classmethod
    def from_pool(cls, pool: ConnectionPool) -> "EntityIndex":
        with pool.connection() as conn:
            with conn.cursor(row_factory=rows.dict_row) as cur:
                cur.execute(
                    """
                    SELECT ea.alias, ea.canonical, ea.entity_id, be.subject
                    FROM entity_aliases ea
                    JOIN bible_entities be ON be.id = ea.entity_id
                    ORDER BY ea.alias
                    """
                )
                alias_rows = cur.fetchall()
                if alias_rows:
                    entries = [
                        EntityIndexEntry(
                            alias=str(row["alias"]).lower(),
                            entity_id=int(row["entity_id"]),
                            canonical=str(row["canonical"]).lower(),
                            subject=str(row["subject"]),
                        )
                        for row in alias_rows
                    ]
                else:
                    cur.execute(
                        "SELECT id, subject, subject_canonical FROM bible_entities ORDER BY subject"
                    )
                    entries = [
                        EntityIndexEntry(
                            alias=str(row["subject_canonical"]),
                            entity_id=int(row["id"]),
                            canonical=str(row["subject_canonical"]),
                            subject=str(row["subject"]),
                        )
                        for row in cur.fetchall()
                    ]
        return cls(entries)

    def match_question(self, question: str, *, max_matches: int) -> list[EntitySeed]:
        if not question.strip():
            return []
        question_lower = question.lower()
        matches: list[EntitySeed] = []
        seen_ids: set[int] = set()

        for entry in self._entries:
            if entry.entity_id in seen_ids:
                continue
            if entry.alias and entry.alias in question_lower:
                seen_ids.add(entry.entity_id)
                matches.append(
                    EntitySeed(
                        entity_id=entry.entity_id,
                        subject=entry.subject,
                        canonical=entry.canonical,
                    )
                )
            if len(matches) >= max_matches:
                return matches

        tokens = set(_tokenize(question_lower))
        if not tokens:
            return matches

        for token in tokens:
            best_entry: EntityIndexEntry | None = None
            best_score = 0.0
            for canonical, entry in self._canonical_index.items():
                score = difflib.SequenceMatcher(None, token, canonical).ratio()
                if score > best_score:
                    best_score = score
                    best_entry = entry
            if best_entry and best_score >= MIN_FUZZY_SCORE and best_entry.entity_id not in seen_ids:
                seen_ids.add(best_entry.entity_id)
                matches.append(
                    EntitySeed(
                        entity_id=best_entry.entity_id,
                        subject=best_entry.subject,
                        canonical=best_entry.canonical,
                    )
                )
            if len(matches) >= max_matches:
                break

        return matches


ENTITY_NEIGHBOR_SQL = """
SELECT
    CASE WHEN ee.source_entity_id = ANY(%(seed_ids)s) THEN ee.source_entity_id ELSE ee.target_entity_id END AS root_id,
    CASE WHEN ee.source_entity_id = ANY(%(seed_ids)s) THEN ee.target_entity_id ELSE ee.source_entity_id END AS neighbor_id,
    ee.weight,
    be.subject,
    be.subject_canonical,
    be.relation,
    be.object,
    be.parent,
    be.chunk_frequency
FROM entity_edges ee
JOIN bible_entities be ON be.id = CASE WHEN ee.source_entity_id = ANY(%(seed_ids)s) THEN ee.target_entity_id ELSE ee.source_entity_id END
WHERE (ee.source_entity_id = ANY(%(seed_ids)s) OR ee.target_entity_id = ANY(%(seed_ids)s))
ORDER BY ee.weight DESC
LIMIT %(limit)s;
"""


def build_entity_graph(
    pool: ConnectionPool,
    index: EntityIndex,
    question: str,
    *,
    max_matches: int,
    max_neighbors_per_seed: int,
    hub_ratio: float,
    min_edge_weight: int,
    total_chunks: int,
) -> EntityGraphSnapshot:
    seeds = index.match_question(question, max_matches=max_matches)
    if not seeds:
        return EntityGraphSnapshot(seeds=[], neighbors=[], boost_map={}, neighbor_map={})

    seed_ids = [seed.entity_id for seed in seeds]
    limit = max_neighbors_per_seed * max(1, len(seeds))
    with pool.connection() as conn:
        with conn.cursor(row_factory=rows.dict_row) as cur:
            cur.execute(
                ENTITY_NEIGHBOR_SQL,
                {
                    "seed_ids": seed_ids,
                    "limit": max(1, limit * 3),  # fetch extras before filtering
                },
            )
            records = cur.fetchall()

    seed_by_id = {seed.entity_id: seed for seed in seeds}
    neighbors_by_root: dict[int, list[EntityNeighbor]] = {seed.entity_id: [] for seed in seeds}
    boost_map: dict[str, float] = {seed.canonical.lower(): 1.0 for seed in seeds}

    for record in records:
        root_id = int(record["root_id"])
        neighbor_id = int(record["neighbor_id"])
        if neighbor_id == root_id or root_id not in neighbors_by_root:
            continue

        weight = int(record["weight"])
        if weight < max(1, min_edge_weight):
            continue

        chunk_frequency = int(record["chunk_frequency"] or 0)
        if total_chunks > 0:
            freq_ratio = chunk_frequency / total_chunks
            if freq_ratio >= hub_ratio:
                continue

        canonical = str(record["subject_canonical"]).lower()
        score = _edge_score(weight=weight, chunk_frequency=chunk_frequency)

        neighbor = EntityNeighbor(
            entity_id=neighbor_id,
            subject=str(record["subject"]),
            canonical=canonical,
            relation=str(record["relation"]),
            object=str(record["object"]),
            parent=record.get("parent"),
            weight=weight,
            score=score,
            root_subject=seed_by_id[root_id].subject,
        )

        bucket = neighbors_by_root[root_id]
        if len(bucket) >= max_neighbors_per_seed:
            continue
        bucket.append(neighbor)
        boost_map[canonical] = max(boost_map.get(canonical, 0.0), score)

    neighbor_map: dict[str, list[EntityNeighbor]] = {}
    flattened: list[EntityNeighbor] = []
    for seed in seeds:
        bucket = neighbors_by_root.get(seed.entity_id, [])
        if not bucket:
            continue
        bucket.sort(key=lambda item: item.score, reverse=True)
        neighbor_map[seed.subject] = bucket
        flattened.extend(bucket)

    flattened.sort(key=lambda item: item.score, reverse=True)
    return EntityGraphSnapshot(
        seeds=seeds,
        neighbors=flattened,
        boost_map=boost_map,
        neighbor_map=neighbor_map,
    )


def summarize_graph(
    snapshot: EntityGraphSnapshot,
    *,
    max_roots: int = 3,
    max_neighbors: int = 4,
) -> str:
    if not snapshot.neighbors:
        return ""

    lines: list[str] = []
    for seed in snapshot.seeds[:max_roots]:
        bucket = snapshot.neighbor_map.get(seed.subject)
        if not bucket:
            continue
        trimmed = bucket[:max_neighbors]
        rendered = ", ".join(
            f"{item.subject} ({item.object}, w={item.weight})" for item in trimmed
        )
        lines.append(f"{seed.subject}: {rendered}")
    return "\n".join(lines)


def _edge_score(*, weight: int, chunk_frequency: int) -> float:
    freq = max(1, chunk_frequency)
    penalty = max(1.0, math.log(freq + 1))
    return round(weight / penalty, 4)


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def serialize_graph(snapshot: EntityGraphSnapshot, *, max_neighbors: int | None = None) -> list[dict[str, object]]:
    if not snapshot.neighbor_map:
        return []
    payload: list[dict[str, object]] = []
    for seed in snapshot.seeds:
        bucket = snapshot.neighbor_map.get(seed.subject)
        if not bucket:
            continue
        if max_neighbors is not None:
            bucket = bucket[:max_neighbors]
        neighbors = [
            {
                "name": neighbor.subject,
                "canonical": neighbor.canonical,
                "type": neighbor.object,
                "weight": neighbor.weight,
                "score": neighbor.score,
            }
            for neighbor in bucket
        ]
        payload.append(
            {
                "seed": seed.subject,
                "canonical": seed.canonical,
                "neighbors": neighbors,
            }
        )
    return payload


__all__ = [
    "EntityGraphSnapshot",
    "EntityIndex",
    "build_entity_graph",
    "summarize_graph",
    "serialize_graph",
]
