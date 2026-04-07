"""Action graph utilities derived from entity_relations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from psycopg import rows
from psycopg_pool import ConnectionPool

from .entity_graph import EntityGraphSnapshot, EntitySeed


@dataclass(slots=True)
class ActionNeighbor:
    direction: Literal["outbound", "inbound"]
    action: str
    partner_name: str
    partner_canonical: str
    weight: int


@dataclass(slots=True)
class ActionNeighborGroup:
    seed: EntitySeed
    outbound: list[ActionNeighbor]
    inbound: list[ActionNeighbor]


ACTION_OUTBOUND_SQL = """
SELECT
    er.subject_entity_id AS seed_id,
    er.action,
    er.object_entity_id AS partner_id,
    COUNT(*) AS weight,
    be.subject AS partner_name,
    be.subject_canonical AS partner_canonical
FROM entity_relations er
JOIN bible_entities be ON be.id = er.object_entity_id
WHERE er.subject_entity_id = ANY(%(seed_ids)s)
GROUP BY er.subject_entity_id, er.action, er.object_entity_id, be.subject, be.subject_canonical
ORDER BY COUNT(*) DESC
LIMIT %(limit)s;
"""


ACTION_INBOUND_SQL = """
SELECT
    er.object_entity_id AS seed_id,
    er.action,
    er.subject_entity_id AS partner_id,
    COUNT(*) AS weight,
    be.subject AS partner_name,
    be.subject_canonical AS partner_canonical
FROM entity_relations er
JOIN bible_entities be ON be.id = er.subject_entity_id
WHERE er.object_entity_id = ANY(%(seed_ids)s)
GROUP BY er.object_entity_id, er.action, er.subject_entity_id, be.subject, be.subject_canonical
ORDER BY COUNT(*) DESC
LIMIT %(limit)s;
"""


def build_action_graph(
    pool: ConnectionPool,
    snapshot: EntityGraphSnapshot,
    *,
    max_neighbors: int,
    min_weight: int,
) -> list[ActionNeighborGroup]:
    if not snapshot.seeds:
        return []

    seed_ids = [seed.entity_id for seed in snapshot.seeds]
    with pool.connection() as conn:
        with conn.cursor(row_factory=rows.dict_row) as cur:
            cur.execute(
                ACTION_OUTBOUND_SQL,
                {
                    "seed_ids": seed_ids,
                    "limit": max_neighbors * max(1, len(seed_ids)),
                },
            )
            outbound_rows = cur.fetchall()
            cur.execute(
                ACTION_INBOUND_SQL,
                {
                    "seed_ids": seed_ids,
                    "limit": max_neighbors * max(1, len(seed_ids)),
                },
            )
            inbound_rows = cur.fetchall()

    groups: dict[int, ActionNeighborGroup] = {
        seed.entity_id: ActionNeighborGroup(seed=seed, outbound=[], inbound=[])
        for seed in snapshot.seeds
    }

    _populate_neighbors(
        rows=outbound_rows,
        groups=groups,
        direction="outbound",
        max_neighbors=max_neighbors,
        min_weight=min_weight,
    )
    _populate_neighbors(
        rows=inbound_rows,
        groups=groups,
        direction="inbound",
        max_neighbors=max_neighbors,
        min_weight=min_weight,
    )

    return [group for group in groups.values() if group.outbound or group.inbound]


def _populate_neighbors(
    *,
    rows: Sequence[dict[str, object]],
    groups: dict[int, ActionNeighborGroup],
    direction: Literal["outbound", "inbound"],
    max_neighbors: int,
    min_weight: int,
) -> None:
    seen_counts: dict[int, int] = {seed_id: 0 for seed_id in groups}
    for row in rows:
        seed_id = int(row["seed_id"])
        group = groups.get(seed_id)
        if not group:
            continue
        if seen_counts[seed_id] >= max_neighbors:
            continue
        weight = int(row["weight"])
        if weight < min_weight:
            continue
        neighbor = ActionNeighbor(
            direction=direction,
            action=str(row["action"]),
            partner_name=str(row["partner_name"]),
            partner_canonical=str(row["partner_canonical"]),
            weight=weight,
        )
        if direction == "outbound":
            group.outbound.append(neighbor)
        else:
            group.inbound.append(neighbor)
        seen_counts[seed_id] += 1


def summarize_actions(groups: Sequence[ActionNeighborGroup], *, max_groups: int = 3) -> str:
    if not groups:
        return ""
    lines: list[str] = []
    for group in groups[:max_groups]:
        if not (group.outbound or group.inbound):
            continue
        segments: list[str] = []
        if group.outbound:
            outbound_text = ", ".join(
                f"{neighbor.action} → {neighbor.partner_name} (w={neighbor.weight})"
                for neighbor in group.outbound
            )
            segments.append(f"acts: {outbound_text}")
        if group.inbound:
            inbound_text = ", ".join(
                f"{neighbor.action} ← {neighbor.partner_name} (w={neighbor.weight})"
                for neighbor in group.inbound
            )
            segments.append(f"receives: {inbound_text}")
        if segments:
            lines.append(f"{group.seed.subject}: " + "; ".join(segments))
    return "\n".join(lines)


def serialize_actions(groups: Sequence[ActionNeighborGroup]) -> list[dict[str, object]]:
    if not groups:
        return []
    payload: list[dict[str, object]] = []
    for group in groups:
        payload.append(
            {
                "seed": group.seed.subject,
                "canonical": group.seed.canonical,
                "outbound": [
                    {
                        "action": neighbor.action,
                        "target": neighbor.partner_name,
                        "canonical": neighbor.partner_canonical,
                        "weight": neighbor.weight,
                    }
                    for neighbor in group.outbound
                ],
                "inbound": [
                    {
                        "action": neighbor.action,
                        "source": neighbor.partner_name,
                        "canonical": neighbor.partner_canonical,
                        "weight": neighbor.weight,
                    }
                    for neighbor in group.inbound
                ],
            }
        )
    return payload


__all__ = [
    "ActionNeighbor",
    "ActionNeighborGroup",
    "build_action_graph",
    "summarize_actions",
    "serialize_actions",
]
