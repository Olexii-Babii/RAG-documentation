from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from core.db_async import get_db
from core.dependencies import get_retrieval_service
from repositories.queries import QueryRepository
from schemas.query import QueryResponse, QueryRequest, SourceOut, QueryRead
from services.retrieval import RetrievalService

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def ask_question(
        payload: QueryRequest,
        retrieval: RetrievalService = Depends(get_retrieval_service),
) -> QueryResponse:
    result = await retrieval.answer_question(payload.question, source_ids=payload.source_ids, k=payload.k)
    sources = [
        SourceOut(document_id=c.document_id, title=c.document.title, url=c.document.url, heading_path=c.heading_path)
        for c in result.chunks
    ]

    return QueryResponse(
        query_id=result.query.id,
        answer=result.query.answer,
        sources=sources,
        cache_hit=result.query.cache_hit,
        latency_ms=result.query.latency_ms
    )


@router.get("/query/{query_id}", response_model=QueryRead)
async def get_query(query_id: UUID, session: AsyncSession = Depends(get_db)) -> QueryRead:
    query = await QueryRepository(session).get_by_id(query_id)
    if query is None:
        raise HTTPException(status_code=404, detail=f"Query {query_id} not found")
    return QueryRead.model_validate(query)
