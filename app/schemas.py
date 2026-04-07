"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question text")
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Override for number of chunks to retrieve",
    )


class Citation(BaseModel):
    chunk_id: int
    reference: str
    similarity: float


class RetrievedContext(BaseModel):
    reference: str
    similarity: float
    content: str


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    contexts: List[RetrievedContext]
    prompt_preview: str | None = None
    graph_summary: str | None = None
    graph_neighbors: List["GraphNeighborGroup"] | None = None
    action_summary: str | None = None
    action_neighbors: List["ActionNeighborGroup"] | None = None


class GraphNeighbor(BaseModel):
    name: str
    canonical: str
    type: str
    weight: int
    score: float


class GraphNeighborGroup(BaseModel):
    seed: str
    canonical: str
    neighbors: List[GraphNeighbor]


class ActionEdge(BaseModel):
    action: str
    partner: str
    canonical: str
    weight: int


class ActionNeighborGroup(BaseModel):
    seed: str
    canonical: str
    outbound: List[ActionEdge]
    inbound: List[ActionEdge]


class HealthResponse(BaseModel):
    status: str
