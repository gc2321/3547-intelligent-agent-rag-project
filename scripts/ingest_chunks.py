"""Chunk ingestion pipeline for Bible texts.

Reads numbered `.txt` Bible books, normalizes whitespace, groups verses into
overlapping chunks (~240 tokens, 15% overlap by default), embeds them with a
SentenceTransformer model, and inserts rows into `bible_chunks`.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import psycopg
import typer
from sentence_transformers import SentenceTransformer

VERSE_PATTERN = re.compile(r"(?P<chapter>\d+):(?P<verse>\d+)\s+")


@dataclass(frozen=True)
class Verse:
    chapter: int
    verse: int
    text: str

    @property
    def token_count(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class Chunk:
    book: str
    chapter: int
    verse_start: int
    verse_end: int
    text: str
    token_count: int
    chunk_index: int
    source_path: str


def normalize_whitespace(text: str) -> str:
    text = text.replace("\ufeff", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def flatten_to_line(text: str) -> str:
    flat = re.sub(r"\s+", " ", text)
    return flat.strip()


def natural_sort_key(text: str) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def infer_book_name(path: Path) -> str:
    stem = path.stem
    parts = stem.split("_", 1)
    candidate = parts[1] if len(parts) == 2 and parts[0].isdigit() else stem
    readable = re.sub(r"[-_]+", " ", candidate).strip()
    if not readable:
        return "Unknown"
    tokens = [token.capitalize() if not token.isdigit() else token for token in readable.split()]
    return " ".join(tokens)


def parse_verses(raw_text: str) -> List[Verse]:
    normalized = flatten_to_line(normalize_whitespace(raw_text))
    verses: List[Verse] = []
    matches = list(VERSE_PATTERN.finditer(normalized))
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
        verse_text = normalized[start:end].strip()
        if not verse_text:
            continue
        verses.append(
            Verse(
                chapter=int(match.group("chapter")),
                verse=int(match.group("verse")),
                text=verse_text,
            )
        )
    return verses


def chunk_verses(verses: Sequence[Verse], max_tokens: int, overlap_tokens: int) -> List[List[Verse]]:
    chunks: List[List[Verse]] = []
    current: List[Verse] = []
    token_total = 0
    for verse in verses:
        verse_tokens = verse.token_count or 1
        if current and token_total + verse_tokens > max_tokens:
            chunks.append(current)
            if overlap_tokens > 0:
                overlap: List[Verse] = []
                carry = 0
                for v in reversed(current):
                    overlap.append(v)
                    carry += v.token_count
                    if carry >= overlap_tokens:
                        break
                current = list(reversed(overlap))
                token_total = sum(v.token_count for v in current)
            else:
                current = []
                token_total = 0
        current.append(verse)
        token_total += verse_tokens
    if current:
        chunks.append(current)
    return chunks


def group_by_chapter(verses: Sequence[Verse]) -> List[List[Verse]]:
    grouped: List[List[Verse]] = []
    buffer: List[Verse] = []
    last_chapter: int | None = None
    for verse in verses:
        if last_chapter is None or verse.chapter == last_chapter:
            buffer.append(verse)
            last_chapter = verse.chapter
            continue
        grouped.append(buffer)
        buffer = [verse]
        last_chapter = verse.chapter
    if buffer:
        grouped.append(buffer)
    return grouped


def format_embedding(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


def load_book_chunks(path: Path, max_tokens: int, overlap_tokens: int) -> List[Chunk]:
    raw_text = path.read_text(encoding="utf-8")
    verses = parse_verses(raw_text)
    if not verses:
        return []
    book = infer_book_name(path)
    chunks: List[Chunk] = []
    chunk_index = 0
    for chapter in group_by_chapter(verses):
        chapter_chunks = chunk_verses(chapter, max_tokens, overlap_tokens)
        for segment in chapter_chunks:
            chunk_text = " ".join(v.text for v in segment).strip()
            if not chunk_text:
                continue
            chunks.append(
                Chunk(
                    book=book,
                    chapter=segment[0].chapter,
                    verse_start=segment[0].verse,
                    verse_end=segment[-1].verse,
                    text=chunk_text,
                    token_count=sum(v.token_count for v in segment),
                    chunk_index=chunk_index,
                    source_path=str(path),
                )
            )
            chunk_index += 1
    return chunks


def resolve_files(data_dir: Path, glob_pattern: str) -> List[Path]:
    files = sorted(data_dir.glob(glob_pattern), key=lambda p: natural_sort_key(p.name))
    if not files and data_dir.name == "bible" and data_dir.parent.exists():
        fallback = data_dir.parent
        files = sorted(fallback.glob(glob_pattern), key=lambda p: natural_sort_key(p.name))
    return files


def insert_chunks(
    conn: psycopg.Connection,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
) -> None:
    sql = "INSERT INTO bible_chunks (book, chapter, verses, content, embedding) VALUES (%s, %s, %s, %s, %s::vector)"
    with conn.cursor() as cur:
        for payload, embedding in zip(chunks, embeddings, strict=True):
            verse_span = (
                f"{payload.verse_start}"
                if payload.verse_start == payload.verse_end
                else f"{payload.verse_start}-{payload.verse_end}"
            )
            cur.execute(
                sql,
                (
                    payload.book,
                    payload.chapter,
                    verse_span,
                    payload.text,
                    format_embedding(embedding),
                ),
            )


def build_conninfo(
    db_url: str | None,
    host: str,
    port: int,
    dbname: str,
    user: str,
    password: str,
) -> str:
    if db_url:
        return db_url
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def main(
    data_dir: Path = typer.Option(Path("data/bible"), help="Directory with .txt Bible files"),
    glob_pattern: str = typer.Option("*.txt", help="Glob to pick Bible files"),
    db_url: str | None = typer.Option(None, envvar="DATABASE_URL", help="Full psycopg conninfo"),
    db_host: str = typer.Option("localhost", help="Postgres host"),
    db_port: int = typer.Option(5433, help="Postgres port"),
    db_name: str = typer.Option("bible_rag", help="Database name"),
    db_user: str = typer.Option("postgres", help="Database user"),
    db_password: str = typer.Option("postgres", help="Database password"),
    chunk_tokens: int = typer.Option(120, min=50, help="Target tokens per chunk"),
    overlap_ratio: float = typer.Option(0.25, min=0.0, max=0.5, help="Chunk overlap as a fraction"),
    model_name: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformer model name"
    ),
    reset_book: bool = typer.Option(True, help="Delete prior chunks for each book before inserting"),
    batch_size: int = typer.Option(32, help="Embedding batch size"),
) -> None:
    files = resolve_files(data_dir, glob_pattern)
    if not files:
        typer.echo(f"No .txt files matched {glob_pattern} under {data_dir}", err=True)
        raise typer.Exit(code=1)

    conninfo = build_conninfo(db_url, db_host, db_port, db_name, db_user, db_password)
    overlap_tokens = int(math.ceil(chunk_tokens * overlap_ratio)) if overlap_ratio > 0 else 0
    typer.echo(
        f"Loading {len(files)} files from {files[0].parent} | chunk~{chunk_tokens} tokens, overlap~{overlap_tokens} tokens"
    )

    model = SentenceTransformer(model_name)

    with psycopg.connect(conninfo) as conn:
        for file_path in files:
            book_chunks = load_book_chunks(file_path, chunk_tokens, overlap_tokens)
            if not book_chunks:
                typer.echo(f"Skipping {file_path.name} (no verses parsed)")
                continue
            if reset_book:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM bible_chunks WHERE book = %s", (book_chunks[0].book,))
            texts = [chunk.text for chunk in book_chunks]
            embeddings_array = model.encode(
                texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True
            )
            embeddings = embeddings_array.tolist()
            insert_chunks(conn, book_chunks, embeddings)
            conn.commit()
            typer.echo(f"Inserted {len(book_chunks)} chunks for {book_chunks[0].book}")


if __name__ == "__main__":
    typer.run(main)
