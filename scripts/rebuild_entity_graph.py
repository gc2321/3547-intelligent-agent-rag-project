"""Utility script to rebuild entity co-occurrence edges and stats."""

from __future__ import annotations

from typing import Optional

import psycopg
import typer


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


def rebuild_edges(
    *,
    conninfo: str,
) -> None:
    with psycopg.connect(conninfo) as conn:
        with conn.cursor() as cur:
            typer.echo("Truncating existing entity_edges data...")
            cur.execute("TRUNCATE TABLE entity_edges")

            typer.echo("Rebuilding co-occurrence weights (this may take a minute)...")
            cur.execute(
                """
                INSERT INTO entity_edges (source_entity_id, target_entity_id, weight)
                SELECT
                    LEAST(ce1.entity_id, ce2.entity_id) AS source_id,
                    GREATEST(ce1.entity_id, ce2.entity_id) AS target_id,
                    COUNT(*) AS weight
                FROM chunk_entities ce1
                JOIN chunk_entities ce2
                    ON ce1.chunk_id = ce2.chunk_id
                   AND ce1.entity_id < ce2.entity_id
                GROUP BY source_id, target_id
                """
            )
            typer.echo(f"Inserted {cur.rowcount or 0} weighted edges.")

            typer.echo("Updating chunk frequency stats...")
            cur.execute(
                """
                UPDATE bible_entities AS be
                SET chunk_frequency = COALESCE(freq.freq, 0)
                FROM (
                    SELECT entity_id, COUNT(*) AS freq
                    FROM chunk_entities
                    GROUP BY entity_id
                ) AS freq
                WHERE be.id = freq.entity_id
                """
            )
            cur.execute(
                "UPDATE bible_entities SET chunk_frequency = 0 WHERE id NOT IN (SELECT DISTINCT entity_id FROM chunk_entities)"
            )

        conn.commit()
    typer.echo("Entity edges and stats refreshed.")


def main(
    db_url: Optional[str] = typer.Option(None, envvar="DATABASE_URL", help="Full psycopg conninfo"),
    db_host: str = typer.Option("localhost", help="Postgres host"),
    db_port: int = typer.Option(5433, help="Postgres port"),
    db_name: str = typer.Option("bible_rag", help="Database name"),
    db_user: str = typer.Option("postgres", help="Database user"),
    db_password: str = typer.Option("postgres", help="Database password"),
) -> None:
    conninfo = build_conninfo(db_url, db_host, db_port, db_name, db_user, db_password)
    rebuild_edges(conninfo=conninfo)


if __name__ == "__main__":
    typer.run(main)
