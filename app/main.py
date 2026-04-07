"""FastAPI application exposing the Bible GraphRAG endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Annotated, cast

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import logging
import os

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from sentence_transformers import SentenceTransformer
from psycopg_pool import ConnectionPool

from .config import settings
from .llm import LLMClient
from . import action_graph, entity_graph, retrieval
from .schemas import (
    ActionEdge,
    ActionNeighborGroup,
    AskRequest,
    AskResponse,
    Citation,
    GraphNeighbor,
    GraphNeighborGroup,
    HealthResponse,
    RetrievedContext,
)

logger = logging.getLogger(__name__)


class AppState:
    pool: ConnectionPool
    embedder: SentenceTransformer
    llm: LLMClient
    entity_index: entity_graph.EntityIndex
    chunk_count: int


def _create_pool() -> ConnectionPool:
    pool = ConnectionPool(
        conninfo=settings.conninfo,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        num_workers=settings.db_pool_max_size,
        timeout=10,
    )
    pool.open(wait=True)
    return cast(ConnectionPool, pool)


def _create_embedder() -> SentenceTransformer:
    logger.info("Loading embedding model %s", settings.embedding_model)
    model = SentenceTransformer(settings.embedding_model)
    return model


def _create_llm() -> LLMClient:
    logger.info("Configuring LLM provider=%s model=%s", settings.llm_provider, settings.llm_model)
    return LLMClient(
        provider=settings.llm_provider,
        model=settings.llm_model,
        base_url=settings.ollama_url,
        timeout=settings.llm_timeout,
        max_prompt_chars=settings.max_prompt_chars,
        max_answer_chars=settings.max_answer_chars,
    )


def _build_entity_index(pool: ConnectionPool) -> entity_graph.EntityIndex:
    logger.info("Loading entity alias index")
    return entity_graph.EntityIndex.from_pool(pool)


def _load_chunk_count(pool: ConnectionPool) -> int:
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM bible_chunks")
            row = cur.fetchone()
    if not row:
        return 0
    return int(row[0] or 0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = _create_pool()
    embedder = _create_embedder()
    llm_client = _create_llm()
    entity_index = _build_entity_index(pool)
    chunk_count = _load_chunk_count(pool)
    app.state.pool = pool
    app.state.embedder = embedder
    app.state.llm = llm_client
    app.state.entity_index = entity_index
    app.state.chunk_count = chunk_count
    logger.info("Application startup complete")
    try:
        yield
    finally:
        logger.info("Shutting down application")
        pool.close()


app = FastAPI(title="Bible GraphRAG API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_state(request: Request) -> AppState:
    try:
        return request.app.state  # type: ignore[return-value]
    except AttributeError as exc:  # pragma: no cover - startup guard
        raise HTTPException(status_code=503, detail="Service not ready") from exc


StateDep = Annotated[AppState, Depends(get_state)]


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def _embed_question(embedder: SentenceTransformer, question: str) -> list[float]:
    vector = embedder.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    )
    return vector[0].tolist()


@app.post("/ask", response_model=AskResponse, tags=["chat"])
async def ask(payload: AskRequest, state: StateDep) -> AskResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    requested_top_k = payload.top_k or settings.default_top_k
    top_k = max(1, min(settings.max_top_k, requested_top_k))

    try:
        query_vector = _embed_question(state.embedder, question)
    except Exception as exc:  # pragma: no cover - runtime guard
        logger.exception("Embedding failed")
        raise HTTPException(status_code=500, detail="Failed to embed question") from exc

    try:
        graph_snapshot = entity_graph.build_entity_graph(
            state.pool,
            state.entity_index,
            question,
            max_matches=settings.entity_seed_limit,
            max_neighbors_per_seed=settings.entity_neighbor_limit,
            hub_ratio=settings.entity_hub_ratio,
            min_edge_weight=settings.entity_min_edge_weight,
            total_chunks=state.chunk_count,
        )
        contexts = retrieval.search_chunks(
            state.pool,
            query_vector,
            top_k=top_k,
            min_similarity=settings.min_similarity,
            snippet_chars=settings.snippet_chars,
            question=question,
            graph_snapshot=graph_snapshot,
        )
    except Exception as exc:  # pragma: no cover
        logger.exception("Database retrieval failed")
        raise HTTPException(status_code=500, detail="Failed to query database") from exc

    graph_summary = entity_graph.summarize_graph(
        graph_snapshot,
        max_roots=settings.entity_summary_roots,
        max_neighbors=settings.entity_summary_neighbors,
    )
    graph_neighbors_payload = entity_graph.serialize_graph(
        graph_snapshot,
        max_neighbors=settings.entity_neighbor_limit,
    )
    graph_neighbors: list[GraphNeighborGroup] = []
    for item in graph_neighbors_payload:
        neighbors_raw = item.get("neighbors")
        neighbors_data: list[dict[str, object]]
        if isinstance(neighbors_raw, list):
            neighbors_data = neighbors_raw  # type: ignore[assignment]
        else:
            neighbors_data = []
        neighbor_models: list[GraphNeighbor] = []
        for neighbor in neighbors_data:
            raw_weight = neighbor.get("weight")
            if isinstance(raw_weight, (int, float)):
                weight_value = int(raw_weight)
            else:
                weight_value = 0
            raw_score = neighbor.get("score")
            if isinstance(raw_score, (int, float)):
                score_value = float(raw_score)
            else:
                score_value = 0.0
            neighbor_models.append(
                GraphNeighbor(
                    name=str(neighbor.get("name", "")),
                    canonical=str(neighbor.get("canonical", "")),
                    type=str(neighbor.get("type", "")),
                    weight=weight_value,
                    score=score_value,
                )
            )
        graph_neighbors.append(
            GraphNeighborGroup(
                seed=str(item.get("seed", "")),
                canonical=str(item.get("canonical", "")),
                neighbors=neighbor_models,
            )
        )

    action_groups = action_graph.build_action_graph(
        state.pool,
        graph_snapshot,
        max_neighbors=settings.action_neighbors_per_seed,
        min_weight=settings.action_min_weight,
    )
    action_summary = action_graph.summarize_actions(
        action_groups,
        max_groups=settings.action_summary_limit,
    )
    action_neighbors_payload = action_graph.serialize_actions(action_groups)
    action_neighbors: list[ActionNeighborGroup] = []
    for group in action_neighbors_payload:
        outbound_edges: list[ActionEdge] = []
        outbound_raw = group.get("outbound")
        if isinstance(outbound_raw, list):
            for edge in outbound_raw:
                raw_weight = edge.get("weight")
                weight_value = int(raw_weight) if isinstance(raw_weight, (int, float)) else 0
                outbound_edges.append(
                    ActionEdge(
                        action=str(edge.get("action", "")),
                        partner=str(edge.get("target", "")),
                        canonical=str(edge.get("canonical", "")),
                        weight=weight_value,
                    )
                )
        inbound_edges: list[ActionEdge] = []
        inbound_raw = group.get("inbound")
        if isinstance(inbound_raw, list):
            for edge in inbound_raw:
                raw_weight = edge.get("weight")
                weight_value = int(raw_weight) if isinstance(raw_weight, (int, float)) else 0
                inbound_edges.append(
                    ActionEdge(
                        action=str(edge.get("action", "")),
                        partner=str(edge.get("source", "")),
                        canonical=str(edge.get("canonical", "")),
                        weight=weight_value,
                    )
                )
        action_neighbors.append(
            ActionNeighborGroup(
                seed=str(group.get("seed", "")),
                canonical=str(group.get("canonical", "")),
                outbound=outbound_edges,
                inbound=inbound_edges,
            )
        )

    answer_text, citations_raw, prompt_used = state.llm.generate(
        question,
        contexts,
        graph_summary=graph_summary,
        action_summary=action_summary,
    )
    citations: list[Citation] = []
    for item in citations_raw:
        raw_chunk_id = item.get("chunk_id")
        chunk_id = raw_chunk_id if isinstance(raw_chunk_id, int) else 0

        raw_similarity = item.get("similarity")
        if isinstance(raw_similarity, (int, float)):
            similarity = float(raw_similarity)
        else:
            similarity = 0.0

        reference_value = item.get("reference")
        reference = reference_value if isinstance(reference_value, str) else ""

        citations.append(
            Citation(
                chunk_id=chunk_id,
                reference=reference,
                similarity=similarity,
            )
        )
    context_payload = [
        RetrievedContext(
            reference=chunk.reference,
            similarity=chunk.similarity,
            content=chunk.content,
        )
        for chunk in contexts
    ]
    prompt_preview = prompt_used or ""
    return AskResponse(
        answer=answer_text,
        citations=citations,
        contexts=context_payload,
        prompt_preview=prompt_preview,
        graph_summary=graph_summary or None,
        graph_neighbors=graph_neighbors or None,
        action_summary=action_summary or None,
        action_neighbors=action_neighbors or None,
    )
