from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    embedding_model: str
    rag_store: str


class EmbedRequest(BaseModel):
    tenant: str = Field(..., min_length=1)
    texts: List[str] = Field(..., min_length=1)


class EmbedResponse(BaseModel):
    vectors: List[list[float]]


class Document(BaseModel):
    id: Optional[str] = None
    title: Optional[str] = None
    text: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    tenant: str = Field(..., min_length=1)
    documents: List[Document] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    inserted: int


class DeleteRequest(BaseModel):
    tenant: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    kb_id: Optional[str] = None


class DeleteResponse(BaseModel):
    deleted: int


class QueryRequest(BaseModel):
    tenant: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = None
    kb_ids: Optional[List[str]] = None


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    query: str
    matches: List[RetrievedChunk]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    tenant: str = Field(..., min_length=1)
    messages: List[ChatMessage] = Field(..., min_length=1)
    top_k: Optional[int] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    kb_ids: Optional[List[str]] = None
    stream: bool = True


class ErrorResponse(BaseModel):
    detail: str
