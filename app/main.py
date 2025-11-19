from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator, Dict, List

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import ValidationError

from .config import Settings, get_settings
from .metrics import CHAT_REQUESTS, EMBED_REQUESTS, INGEST_REQUESTS, QUERY_REQUESTS, CHAT_LATENCY, track_latency
from .ollama_client import OllamaClient
from .rag import RAGPipeline, generate_doc_id
from .schemas import (
    ChatRequest,
    Document,
    EmbedRequest,
    EmbedResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)
from .store import VectorStore

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM/RAG Service", version="0.1.0")


def get_pipeline(settings: Settings = Depends(get_settings)) -> RAGPipeline:
    if not hasattr(app.state, "pipeline"):
        store = VectorStore(settings)
        ollama = OllamaClient(settings)
        app.state.pipeline = RAGPipeline(settings, store, ollama)
    return app.state.pipeline


async def verify_auth(
    settings: Settings = Depends(get_settings),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    token = settings.auth_token
    if not token:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing or invalid authorization header")
    value = authorization.split(" ", 1)[1]
    if value != token:
        raise HTTPException(status_code=403, detail="invalid auth token")


@app.get("/healthz", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        rag_store=f"chroma:{settings.chroma_path}",
    )


@app.get("/metrics")
async def metrics(settings: Settings = Depends(get_settings)):
    if not settings.metrics_endpoint_enabled:
        return JSONResponse(status_code=404, content={"detail": "metrics disabled"})
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/embed", response_model=EmbedResponse)
async def embed(
    payload: EmbedRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    _: None = Depends(verify_auth),
):
    EMBED_REQUESTS.labels(payload.tenant).inc()
    vectors = await pipeline.embed_texts(payload.texts)
    return EmbedResponse(vectors=vectors)


def _validate_tenant(value: str) -> None:
    if not value or value.isspace():
        raise HTTPException(status_code=400, detail="tenant is required")


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    payload: IngestRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    _: None = Depends(verify_auth),
):
    _validate_tenant(payload.tenant)
    if not payload.documents:
        raise HTTPException(status_code=400, detail="no documents provided")
    INGEST_REQUESTS.labels(payload.tenant).inc()

    docs: List[tuple[str, str, dict]] = []
    for doc in payload.documents:
        docs.append(_to_ingest_tuple(doc))

    inserted = await pipeline.ingest(payload.tenant, docs)
    return IngestResponse(inserted=inserted)


def _to_ingest_tuple(doc: Document) -> tuple[str, str, dict]:
    doc_id = doc.id or generate_doc_id(doc.title)
    meta = dict(doc.metadata)
    if doc.title:
        meta["title"] = doc.title
    return doc_id, doc.text, meta


@app.post("/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
    _: None = Depends(verify_auth),
):
    _validate_tenant(payload.tenant)
    top_k = payload.top_k or settings.default_top_k
    QUERY_REQUESTS.labels(payload.tenant).inc()
    docs, scores, metas = await pipeline.retrieve(payload.tenant, payload.query, top_k)

    matches = []
    for doc, score, meta in zip(docs, scores, metas):
        match = RetrievedChunk(id=str(meta.get("id") or meta.get("source_id") or ""), text=doc, score=float(score), metadata=meta)
        matches.append(match)
    return QueryResponse(query=payload.query, matches=matches)


@app.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
    _: None = Depends(verify_auth),
):
    _validate_tenant(payload.tenant)
    CHAT_REQUESTS.labels(payload.tenant).inc()
    top_k = payload.top_k or settings.default_top_k
    temperature = payload.temperature if payload.temperature is not None else settings.default_temperature
    max_tokens = payload.max_tokens if payload.max_tokens is not None else settings.default_max_tokens

    system: Dict[str, str] = {"role": "system", "content": "You are a helpful assistant."}
    messages: List[Dict[str, str]] = []
    if payload.messages and payload.messages[0].role == "system":
        system = {"role": "system", "content": payload.messages[0].content}
        messages = [{"role": m.role, "content": m.content} for m in payload.messages[1:]]
    else:
        messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    messages.insert(0, system)

    stream_gen, docs, scores, metas = await pipeline.chat(
        payload.tenant,
        messages,
        top_k=top_k,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    async def event_stream() -> AsyncIterator[bytes]:
        with track_latency(CHAT_LATENCY):
            try:
                for doc, score, meta in zip(docs, scores, metas):
                    metadata = dict(meta)
                    yield _encode_event({"type": "context", "text": doc, "score": score, "metadata": metadata})
                async for chunk in stream_gen:
                    yield _encode_event({"type": "content", "text": chunk})
                yield _encode_event({"type": "done"})
            except Exception as exc:
                logger.exception("chat stream failed")
                yield _encode_event({"type": "error", "message": str(exc)})

    headers = {"X-Tenant": payload.tenant, "Content-Type": "application/x-ndjson"}
    return StreamingResponse(event_stream(), media_type="application/x-ndjson", headers=headers)


def _encode_event(data: dict) -> bytes:
    return (json.dumps(data) + "\n").encode("utf-8")


@app.exception_handler(ValidationError)
async def validation_exception_handler(_: Request, exc: ValidationError):
    return JSONResponse(status_code=422, content=ErrorResponse(detail=str(exc)).model_dump())


@app.on_event("shutdown")
async def shutdown_event():
    pipeline: RAGPipeline | None = getattr(app.state, "pipeline", None)
    if pipeline and hasattr(pipeline, "ollama"):
        await pipeline.ollama.close()
