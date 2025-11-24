from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator, Dict, List

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import ValidationError

from .config import Settings, get_settings
from .metrics import CHAT_REQUESTS, EMBED_REQUESTS, INGEST_REQUESTS, QUERY_REQUESTS, CHAT_LATENCY, track_latency
from .ollama_client import OllamaClient
from .parsers import UnsupportedDocumentError, extract_text_from_upload
from .rag import RAGPipeline, generate_doc_id
from .schemas import (
    ChatRequest,
    DeleteRequest,
    DeleteResponse,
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

    try:
        inserted = await pipeline.ingest(payload.tenant, docs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(inserted=inserted)


@app.delete("/documents", response_model=DeleteResponse)
async def delete_document(
    payload: DeleteRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    _: None = Depends(verify_auth),
):
    _validate_tenant(payload.tenant)
    deleted = pipeline.delete(payload.tenant, doc_id=payload.doc_id, kb_id=payload.kb_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="document not found")
    return DeleteResponse(deleted=deleted)


def _to_ingest_tuple(doc: Document) -> tuple[str, str, dict]:
    doc_id = doc.id or generate_doc_id(doc.title)
    meta = dict(doc.metadata)
    if doc.title:
        meta["title"] = doc.title
    if not doc.text.strip():
        raise HTTPException(status_code=400, detail="Document text cannot be empty")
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
    docs, scores, metas = await pipeline.retrieve(payload.tenant, payload.query, top_k, kb_ids=payload.kb_ids)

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

    try:
        stream_gen, docs, scores, metas = await pipeline.chat(
            payload.tenant,
            messages,
            top_k=top_k,
            temperature=temperature,
            max_tokens=max_tokens,
            kb_ids=payload.kb_ids,
        )
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=f"Ollama error: {detail}") from exc
    except Exception as exc:
        logger.exception("chat pipeline failed")
        raise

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


@app.on_event("startup")
async def warmup_models() -> None:
    settings = get_settings()
    if not settings.warmup_on_start:
        return
    pipeline = get_pipeline(settings)

    try:
        await pipeline.embed_texts([settings.warmup_prompt])
    except Exception as exc:  # pragma: no cover - defensive warmup
        logger.warning("Embedding warmup failed: %s", exc)

    try:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": settings.warmup_prompt},
        ]
        # Fire a minimal non-streaming chat to load the LLM model
        async for _ in pipeline.ollama.chat(messages, stream=False, temperature=0.0, max_tokens=8):
            break
    except Exception as exc:  # pragma: no cover - defensive warmup
        logger.warning("LLM warmup failed: %s", exc)


@app.on_event("shutdown")
async def shutdown_event():
    pipeline: RAGPipeline | None = getattr(app.state, "pipeline", None)
    if pipeline and hasattr(pipeline, "ollama"):
        await pipeline.ollama.close()
@app.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(
    tenant: str = Form(...),
    kb_id: str | None = Form(None),
    title: str | None = Form(None),
    source_type: str | None = Form("file"),
    doc_id: str | None = Form(None),
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
    _: None = Depends(verify_auth),
):
    _validate_tenant(tenant)
    data = await file.read()
    try:
        text = extract_text_from_upload(
            filename=file.filename,
            content_type=file.content_type,
            data=data,
        )
    except UnsupportedDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Parsed document text is empty")
    metadata = {
        "kb_id": kb_id,
        "source_type": source_type or "file",
        "title": title or file.filename or doc_id,
    }
    metadata = {k: v for k, v in metadata.items() if v is not None}
    try:
        inserted = await pipeline.ingest(
            tenant,
            [
                (
                    doc_id or (file.filename or generate_doc_id(title)),
                    text,
                    metadata,
                )
            ],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(inserted=inserted)
