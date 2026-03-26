import os
from fastapi import APIRouter, Request, HTTPException

from rag_api.validators.rag_validator import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StatusResponse,
)
from rag_api.services import rag_service

router = APIRouter(prefix="/rag")


@router.post("/ingest", response_model=IngestResponse)
async def ingest(body: IngestRequest, request: Request):
    state = request.app.state
    data_file = os.path.join(state.settings.DATA_DIR, "data.md")

    result = rag_service.scrape_and_save(body.urls, data_file)

    if result["processed"] == 0:
        raise HTTPException(status_code=422, detail={"errors": result["errors"]})

    text = rag_service.load_text(data_file)
    chunks = rag_service.chunk_text(text)
    stored = rag_service.embed_and_store(chunks, state.collection, state.embedding_model)

    return IngestResponse(
        message="Ingest complete",
        chunks_stored=stored,
        urls_processed=result["processed"],
    )


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request):
    state = request.app.state

    if state.collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet. Call POST /rag/ingest first.")

    answer, context_chunks = rag_service.rag_ask(
        body.question,
        state.collection,
        state.embedding_model,
        state.generative_model,
        body.top_k,
    )
    return QueryResponse(answer=answer, context_chunks=context_chunks)


@router.get("/status", response_model=StatusResponse)
async def status(request: Request):
    state = request.app.state
    return StatusResponse(
        status="ok",
        chunks_in_db=state.collection.count(),
        embedding_model=state.settings.EMBEDDING_MODEL,
        generative_model=state.settings.GEMINI_MODEL,
    )
