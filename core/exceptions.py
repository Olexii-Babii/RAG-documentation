from fastapi import Request
from fastapi.responses import JSONResponse

from core.llm import LLMUnavailableError
from services.ingestion import SourceNotFoundError


async def source_not_found_handler(request: Request, exc: SourceNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": f"Source {exc.source_id} not found"})


async def llm_unavailable_handler(request: Request, exc: LLMUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})
