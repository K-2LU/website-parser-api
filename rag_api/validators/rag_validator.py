from pydantic import BaseModel
from rag_api.utils.constants import DEFAULT_TOP_K


class IngestRequest(BaseModel):
    urls: list[str]


class IngestResponse(BaseModel):
    message: str
    chunks_stored: int
    urls_processed: int


class QueryRequest(BaseModel):
    question: str
    top_k: int = DEFAULT_TOP_K


class QueryResponse(BaseModel):
    answer: str
    context_chunks: list[str]


class StatusResponse(BaseModel):
    status: str
    chunks_in_db: int
    embedding_model: str
    generative_model: str
