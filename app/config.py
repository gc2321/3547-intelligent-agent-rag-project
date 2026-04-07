"""Application configuration utilities."""

from __future__ import annotations

from dataclasses import dataclass
import os


def _env(key: str, default: str | None = None) -> str | None:
    value = os.getenv(key)
    if value is None:
        return default
    return value


@dataclass(slots=True)
class Settings:
    """Simple settings loader backed by environment variables."""

    database_url: str | None = _env("DATABASE_URL")
    db_host: str = _env("DB_HOST", "localhost") or "localhost"
    db_port: int = int(_env("DB_PORT", "5433") or 5433)
    db_name: str = _env("DB_NAME", "bible_rag") or "bible_rag"
    db_user: str = _env("DB_USER", "postgres") or "postgres"
    db_password: str = _env("DB_PASSWORD", "postgres") or "postgres"
    db_pool_min_size: int = int(_env("DB_POOL_MIN", "1") or 1)
    db_pool_max_size: int = int(_env("DB_POOL_MAX", "5") or 5)

    embedding_model: str = _env(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ) or "sentence-transformers/all-MiniLM-L6-v2"
    default_top_k: int = int(_env("DEFAULT_TOP_K", "6") or 6)
    max_top_k: int = int(_env("MAX_TOP_K", "12") or 12)
    min_similarity: float = float(_env("MIN_SIMILARITY", "0.20") or 0.20)
    snippet_chars: int = int(_env("SNIPPET_CHARS", "500") or 500)
    max_answer_chars: int = int(_env("MAX_ANSWER_CHARS", "900") or 900)
    max_prompt_chars: int = int(_env("MAX_PROMPT_CHARS", "8000") or 8000)

    llm_provider: str = (_env("LLM_PROVIDER", "ollama") or "ollama").lower()
    llm_model: str = _env("LLM_MODEL", "llama3") or "llama3"
    ollama_url: str = _env("OLLAMA_URL", "http://127.0.0.1:11434") or "http://127.0.0.1:11434"
    llm_timeout: float = float(_env("LLM_TIMEOUT", "30") or 30)

    entity_seed_limit: int = int(_env("ENTITY_SEED_LIMIT", "3") or 3)
    entity_neighbor_limit: int = int(_env("ENTITY_NEIGHBOR_LIMIT", "5") or 5)
    entity_hub_ratio: float = float(_env("ENTITY_HUB_RATIO", "0.20") or 0.20)
    entity_min_edge_weight: int = int(_env("ENTITY_MIN_EDGE_WEIGHT", "2") or 2)
    entity_summary_roots: int = int(_env("ENTITY_SUMMARY_ROOTS", "3") or 3)
    entity_summary_neighbors: int = int(_env("ENTITY_SUMMARY_NEIGHBORS", "4") or 4)
    action_neighbors_per_seed: int = int(_env("ACTION_NEIGHBOR_LIMIT", "4") or 4)
    action_min_weight: int = int(_env("ACTION_MIN_WEIGHT", "2") or 2)
    action_summary_limit: int = int(_env("ACTION_SUMMARY_LIMIT", "3") or 3)

    @property
    def conninfo(self) -> str:
        """Return psycopg conninfo string."""

        if self.database_url:
            return self.database_url
        return (
            f"host={self.db_host} port={self.db_port} dbname={self.db_name} "
            f"user={self.db_user} password={self.db_password}"
        )


settings = Settings()
