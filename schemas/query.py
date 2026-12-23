from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    source_ids: list[UUID] | None = None
    k: int = 10


class SourceOut(BaseModel):
    document_id: UUID
    title: str | None
    url: str | None
    heading_path: str | None

    model_config = ConfigDict(from_attributes=True)


class QueryResponse(BaseModel):
    query_id: UUID
    answer: str | None
    sources: list[SourceOut]
    cache_hit: bool
    latency_ms: int


class QueryRead(BaseModel):
    question: str
    answer: str | None
    cache_hit: bool
    latency_ms: int

    model_config = ConfigDict(from_attributes=True)
