from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class UploadResult(BaseModel):
    filename: str
    doc_hash: str
    chunks_added: int
    message: str


class UploadResponse(BaseModel):
    status: str
    results: List[UploadResult]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None)
    max_tokens: Optional[int] = Field(default=350)


class Citation(BaseModel):
    tag: str  # [source#chunk_index]
    source: str
    chunk_index: int
    score: float


class ContextChunk(BaseModel):
    text: str
    metadata: Dict[str, Any]
    score: float


class QueryResponse(BaseModel):
    status: str
    answer: str
    citations: List[Citation]
    contexts: List[ContextChunk]
    debug: List[str]


class StatsResponse(BaseModel):
    collection_name: str
    total_chunks: int
    unique_docs: int
    chroma_dir: str
    embedding_model: str


class HealthResponse(BaseModel):
    status: str
    versions: Dict[str, str]
