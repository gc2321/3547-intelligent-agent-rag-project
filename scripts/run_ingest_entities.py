r"""Convenience wrapper for the spaCy entity ingestion pipeline.

Usage (run from the spaCy virtualenv):

    .\.venv_spacy\Scripts\python.exe scripts\run_ingest_entities.py \
        --db-port 5433 --spacy-model en_core_web_trf --chunk-batch-size 64
"""

import argparse

from ingest_entities import RELATION_DEFAULT, run_ingestion


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run spaCy entity ingestion over bible_chunks")
    parser.add_argument("--db-url", dest="db_url", default=None, help="Full psycopg conninfo")
    parser.add_argument("--db-host", dest="db_host", default="localhost", help="Postgres host")
    parser.add_argument("--db-port", dest="db_port", type=int, default=5433, help="Postgres port")
    parser.add_argument("--db-name", dest="db_name", default="bible_rag", help="Database name")
    parser.add_argument("--db-user", dest="db_user", default="postgres", help="Database user")
    parser.add_argument("--db-password", dest="db_password", default="postgres", help="Database password")
    parser.add_argument("--book", dest="book", default=None, help="Only ingest entities for this book")
    parser.add_argument("--limit", dest="limit", type=int, default=None, help="Optional LIMIT")
    parser.add_argument(
        "--relation-label",
        dest="relation_label",
        default=RELATION_DEFAULT,
        help="Relation text stored in bible_entities",
    )
    parser.add_argument(
        "--spacy-model",
        dest="spacy_model",
        default="en_core_web_trf",
        help="spaCy pipeline to load",
    )
    parser.add_argument(
        "--chunk-batch-size",
        dest="chunk_batch_size",
        type=int,
        default=64,
        help="Chunks fetched per DB batch",
    )
    parser.add_argument(
        "--nlp-batch-size",
        dest="nlp_batch_size",
        type=int,
        default=16,
        help="spaCy pipe batch size",
    )
    parser.add_argument(
        "--reset",
        dest="reset",
        action="store_true",
        default=False,
        help="Truncate all entity tables before ingesting (use after re-chunking)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_ingestion(
        db_url=args.db_url,
        db_host=args.db_host,
        db_port=args.db_port,
        db_name=args.db_name,
        db_user=args.db_user,
        db_password=args.db_password,
        book=args.book,
        limit=args.limit,
        relation_label=args.relation_label,
        spacy_model=args.spacy_model,
        chunk_batch_size=args.chunk_batch_size,
        nlp_batch_size=args.nlp_batch_size,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
