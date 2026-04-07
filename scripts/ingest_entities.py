"""spaCy-based entity and triple ingestion for Bible chunks."""

import importlib
import re
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence

import psycopg
import typer

try:  # pragma: no cover - typing aid only
    from spacy.language import Language  # type: ignore[import]
except Exception:  # spaCy may not be installed in every environment
    Language = Any  # type: ignore[assignment]


@dataclass(frozen=True)
class ChunkRow:
    id: int
    book: str
    chapter: int
    verses: str
    content: str


@dataclass(frozen=True)
class EntityMention:
    chunk_id: int
    subject: str
    subject_canonical: str
    alias: str
    relation: str
    object_value: str
    parent: Optional[str]


@dataclass(frozen=True)
class ActionCandidate:
    chunk_id: int
    subject_canonical: str
    object_canonical: str
    action: str
    verb_original: str
    voice: str
    sentence: str
    confidence: float


RELATION_DEFAULT = "HAS_TYPE"
PARENT_BUCKETS = {
    "PERSON": "people",
    "NORP": "people",
    "ORG": "organizations",
    "GPE": "places",
    "LOC": "places",
    "FAC": "places",
    "EVENT": "events",
    "WORK_OF_ART": "works",
    "LAW": "laws",
    "LANGUAGE": "language",
    "DATE": "time",
    "TIME": "time",
}


def normalize_entity_text(text: str) -> str:
    stripped = text.strip().strip("\"'()[]{}:,.;\"")
    normalized = re.sub(r"\s+", " ", stripped)
    return normalized


CANONICAL_OVERRIDES = {
    "people of israel": "israelites",
    "children of israel": "israelites",
    "sons of israel": "israelites",
    "people of god": "israelites",
    "land of egypt": "egypt",
    "egyptians": "egypt",
    "egyptian": "egypt",
}


def canonicalize_subject(text: str) -> str:
    lowered = text.lower().replace("’", "'")
    lowered = re.sub(r"['\"]", "", lowered)
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    lowered = re.sub(r"(?:'s|s')$", "", lowered)
    lowered = CANONICAL_OVERRIDES.get(lowered, lowered)
    return lowered


ACTION_STOP_LEMMAS = {
    "be",
    "have",
    "say",
    "do",
    "come",
    "go",
    "make",
    "see",
}


ACTION_SYNONYMS = {
    "bring": "lead",
    "deliver": "rescue",
    "save": "rescue",
    "serve": "enslave",
    "rule": "govern",
}


def normalize_action_label(lemma: str) -> str:
    cleaned = lemma.lower().strip()
    cleaned = ACTION_SYNONYMS.get(cleaned, cleaned)
    if not cleaned or cleaned in ACTION_STOP_LEMMAS:
        return ""
    return cleaned


def chunk_stream(
    conn: psycopg.Connection,
    book: Optional[str],
    limit: Optional[int],
    batch_size: int,
) -> Iterator[List[ChunkRow]]:
    conditions: list[str] = []
    params: list[object] = []
    if book:
        conditions.append("book = %s")
        params.append(book)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    limit_clause = " LIMIT %s" if limit else ""
    if limit:
        params.append(limit)
    query = (
        "SELECT id, book, chapter, verses, content "
        "FROM bible_chunks "
        f"{where_clause} ORDER BY book, chapter, id{limit_clause}"
    )
    with conn.cursor() as cur:
        cur.execute(query, params)  # type: ignore[arg-type]
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            yield [ChunkRow(*row) for row in rows]


def _extract_mentions_from_doc(
    doc: Any,
    chunk: ChunkRow,
    relation_label: str,
) -> tuple[List[EntityMention], dict[int, str]]:
    mentions: List[EntityMention] = []
    token_map: dict[int, str] = {}
    seen: set[tuple[str, str]] = set()
    for ent in doc.ents:
        subject = normalize_entity_text(ent.text)
        if not subject:
            continue
        canonical = canonicalize_subject(subject)
        if not canonical:
            continue
        key = (canonical, ent.label_)
        if key in seen:
            continue
        seen.add(key)
        mentions.append(
            EntityMention(
                chunk_id=chunk.id,
                subject=subject,
                subject_canonical=canonical,
                alias=subject.lower(),
                relation=relation_label,
                object_value=ent.label_,
                parent=PARENT_BUCKETS.get(ent.label_),
            )
        )
        for token in ent:
            token_map[token.i] = canonical
    return mentions, token_map


def _find_entity_for_token(token: Any, token_map: dict[int, str]) -> Optional[str]:
    for sub in token.subtree:
        canonical = token_map.get(sub.i)
        if canonical:
            return canonical
    return None


def extract_action_candidates(
    doc: Any,
    chunk: ChunkRow,
    token_map: dict[int, str],
) -> List[ActionCandidate]:
    candidates: List[ActionCandidate] = []
    for sent in doc.sents:
        for token in sent:
            if token.pos_ not in {"VERB", "AUX"}:
                continue
            lemma = normalize_action_label(token.lemma_)
            if not lemma:
                continue
            subject: Optional[str] = None
            obj: Optional[str] = None
            voice = "active"
            agent_entity: Optional[str] = None
            patient_entity: Optional[str] = None
            for child in token.children:
                dep = child.dep_
                if dep == "nsubj" and not subject:
                    subject = _find_entity_for_token(child, token_map)
                elif dep in {"dobj", "obj", "pobj", "dative", "attr", "oprd"} and not obj:
                    obj = _find_entity_for_token(child, token_map)
                elif dep == "nsubjpass" and not patient_entity:
                    patient_entity = _find_entity_for_token(child, token_map)
                    voice = "passive"
                elif dep == "agent" and not agent_entity:
                    for grand in child.children:
                        if grand.dep_ == "pobj":
                            agent_entity = _find_entity_for_token(grand, token_map)
                            break
            if voice == "passive":
                if agent_entity and patient_entity:
                    subject = agent_entity
                    obj = patient_entity
                else:
                    continue
            if not subject or not obj:
                continue
            if subject == obj:
                continue
            sentence_text = sent.text.strip()
            candidates.append(
                ActionCandidate(
                    chunk_id=chunk.id,
                    subject_canonical=subject,
                    object_canonical=obj,
                    action=lemma,
                    verb_original=token.text,
                    voice=voice,
                    sentence=sentence_text,
                    confidence=1.0,
                )
            )
    return candidates


def analyze_chunks(
    nlp: Any,
    chunks: Sequence[ChunkRow],
    relation_label: str,
    nlp_batch_size: int,
) -> Iterator[tuple[ChunkRow, List[EntityMention], List[ActionCandidate]]]:
    docs = nlp.pipe((chunk.content for chunk in chunks), batch_size=nlp_batch_size)
    for chunk, doc in zip(chunks, docs):
        mentions, token_map = _extract_mentions_from_doc(doc, chunk, relation_label)
        actions = extract_action_candidates(doc, chunk, token_map)
        yield chunk, mentions, actions


def upsert_entity(
    cur: psycopg.Cursor,
    subject: str,
    subject_canonical: str,
    relation: str,
    object_value: str,
    parent: Optional[str],
) -> int:
    cur.execute(
        """
        INSERT INTO bible_entities (subject, subject_canonical, relation, object, parent)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (subject_canonical, relation, object)
        DO UPDATE SET
            subject = EXCLUDED.subject,
            parent = COALESCE(EXCLUDED.parent, bible_entities.parent)
        RETURNING id
        """,
        (subject, subject_canonical, relation, object_value, parent),
    )
    row = cur.fetchone()
    if not row:
        raise RuntimeError("Failed to upsert entity")
    return int(row[0])


def link_chunk_entity(cur: psycopg.Cursor, chunk_id: int, entity_id: int) -> bool:
    cur.execute(
        "INSERT INTO chunk_entities (chunk_id, entity_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
        (chunk_id, entity_id),
    )
    return cur.rowcount == 1


def increment_chunk_frequency(cur: psycopg.Cursor, entity_id: int) -> None:
    cur.execute(
        "UPDATE bible_entities SET chunk_frequency = chunk_frequency + 1 WHERE id = %s",
        (entity_id,),
    )


def record_entity_alias(
    cur: psycopg.Cursor,
    alias: str,
    canonical: str,
    entity_id: int,
) -> None:
    if not alias or not canonical:
        return
    cur.execute(
        """
        INSERT INTO entity_aliases (alias, canonical, entity_id)
        VALUES (%s, %s, %s)
        ON CONFLICT (alias)
        DO UPDATE SET canonical = EXCLUDED.canonical, entity_id = EXCLUDED.entity_id
        """,
        (alias, canonical, entity_id),
    )


def insert_action_relation(
    cur: psycopg.Cursor,
    *,
    chunk_id: int,
    subject_entity_id: int,
    object_entity_id: int,
    action: str,
    verb_original: str,
    voice: str,
    confidence: float,
    sentence: str,
) -> None:
    cur.execute(
        """
        INSERT INTO entity_relations (
            chunk_id,
            subject_entity_id,
            object_entity_id,
            action,
            verb_original,
            voice,
            confidence,
            sentence
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            chunk_id,
            subject_entity_id,
            object_entity_id,
            action,
            verb_original,
            voice,
            confidence,
            sentence,
        ),
    )


def build_conninfo(
    db_url: Optional[str],
    host: str,
    port: int,
    dbname: str,
    user: str,
    password: str,
) -> str:
    if db_url:
        return db_url
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def reset_entity_tables(conn: psycopg.Connection) -> None:
    """Truncate all entity-related tables in dependency order."""
    with conn.cursor() as cur:
        typer.echo("Resetting entity tables: entity_relations, chunk_entities, entity_aliases, entity_edges, bible_entities...")
        cur.execute(
            "TRUNCATE TABLE entity_relations, chunk_entities, entity_aliases, entity_edges, bible_entities "
            "RESTART IDENTITY"
        )
    conn.commit()
    typer.echo("Entity tables cleared.")


def run_ingestion(
    *,
    db_url: Optional[str],
    db_host: str,
    db_port: int,
    db_name: str,
    db_user: str,
    db_password: str,
    book: Optional[str],
    limit: Optional[int],
    relation_label: str,
    spacy_model: str,
    chunk_batch_size: int,
    nlp_batch_size: int,
    reset: bool,
) -> None:
    conninfo = build_conninfo(db_url, db_host, db_port, db_name, db_user, db_password)
    typer.echo(f"Loading spaCy model '{spacy_model}' for relation '{relation_label}'...")
    nlp = _load_spacy_model(spacy_model)

    with psycopg.connect(conninfo) as conn:
        if reset:
            reset_entity_tables(conn)

    total_chunks = 0
    total_mentions = 0
    total_actions = 0
    with psycopg.connect(conninfo) as conn:
        for batch in chunk_stream(conn, book=book, limit=limit, batch_size=chunk_batch_size):
            analyses = list(analyze_chunks(nlp, batch, relation_label, nlp_batch_size))
            if not analyses:
                total_chunks += len(batch)
                continue
            with conn.cursor() as cur:
                for chunk, mentions, actions in analyses:
                    if not mentions:
                        continue
                    canonical_to_entity: dict[str, int] = {}
                    for mention in mentions:
                        entity_id = upsert_entity(
                            cur,
                            subject=mention.subject,
                            subject_canonical=mention.subject_canonical,
                            relation=mention.relation,
                            object_value=mention.object_value,
                            parent=mention.parent,
                        )
                        canonical_to_entity.setdefault(mention.subject_canonical, entity_id)
                        inserted = link_chunk_entity(cur, mention.chunk_id, entity_id)
                        record_entity_alias(
                            cur,
                            alias=mention.alias,
                            canonical=mention.subject_canonical,
                            entity_id=entity_id,
                        )
                        if inserted:
                            increment_chunk_frequency(cur, entity_id)
                    for action in actions:
                        subject_id = canonical_to_entity.get(action.subject_canonical)
                        object_id = canonical_to_entity.get(action.object_canonical)
                        if not subject_id or not object_id:
                            continue
                        insert_action_relation(
                            cur,
                            chunk_id=action.chunk_id,
                            subject_entity_id=subject_id,
                            object_entity_id=object_id,
                            action=action.action,
                            verb_original=action.verb_original,
                            voice=action.voice,
                            confidence=action.confidence,
                            sentence=action.sentence,
                        )
                        total_actions += 1
                    total_mentions += len(mentions)
            conn.commit()
            total_chunks += len(batch)
            typer.echo(
                f"Processed {total_chunks} chunks ({total_mentions} mentions, {total_actions} actions so far)..."
            )
    typer.echo(
        f"Entity ingestion finished: {total_chunks} chunks scanned, {total_mentions} mentions stored, {total_actions} actions captured."
    )


def _load_spacy_model(model_name: str) -> Any:
    try:
        spacy_module = importlib.import_module("spacy")
    except ImportError as exc:  # pragma: no cover - guard for misconfigured env
        raise RuntimeError(
            "spaCy is not installed in the active environment. Run this script using .venv_spacy per README instructions."
        ) from exc
    return spacy_module.load(model_name)


def main(
    db_url: Optional[str] = typer.Option(None, envvar="DATABASE_URL", help="Full psycopg conninfo"),
    db_host: str = typer.Option("localhost", help="Postgres host"),
    db_port: int = typer.Option(5433, help="Postgres port"),
    db_name: str = typer.Option("bible_rag", help="Database name"),
    db_user: str = typer.Option("postgres", help="Database user"),
    db_password: str = typer.Option("postgres", help="Database password"),
    book: Optional[str] = typer.Option(None, help="Only ingest entities for this book"),
    limit: Optional[int] = typer.Option(None, help="Optional LIMIT on number of chunks"),
    relation_label: str = typer.Option(RELATION_DEFAULT, help="Relation text stored in bible_entities"),
    spacy_model: str = typer.Option("en_core_web_trf", help="spaCy pipeline to load"),
    chunk_batch_size: int = typer.Option(64, min=1, help="How many chunks to pull from Postgres per batch"),
    nlp_batch_size: int = typer.Option(16, min=1, help="spaCy pipe batch size"),
    reset: bool = typer.Option(False, "--reset", help="Truncate all entity tables before ingesting (use after re-chunking)"),
) -> None:
    run_ingestion(
        db_url=db_url,
        db_host=db_host,
        db_port=db_port,
        db_name=db_name,
        db_user=db_user,
        db_password=db_password,
        book=book,
        limit=limit,
        relation_label=relation_label,
        spacy_model=spacy_model,
        chunk_batch_size=chunk_batch_size,
        nlp_batch_size=nlp_batch_size,
        reset=reset,
    )


if __name__ == "__main__":
    typer.run(main)
