from __future__ import annotations

import logging
import math
import time
import uuid
from typing import List, Sequence, Tuple

import structlog

from .config import Settings
from .ollama_client import OllamaClient
from .store import VectorStore

logger = structlog.get_logger(__name__)


def _chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    chunks: List[str] = []
    start = 0
    length = len(text)
    if length <= max_chars:
        return [text]

    step = max_chars - overlap
    while start < length:
        end = min(start + max_chars, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start += step
    return chunks


class RAGPipeline:
    def __init__(self, settings: Settings, store: VectorStore, ollama: OllamaClient) -> None:
        self.settings = settings
        self.store = store
        self.ollama = ollama

    async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return await self.ollama.embed(texts)

    async def ingest(self, tenant: str, documents: Sequence[Tuple[str, str, dict]]) -> int:
        ids: List[str] = []
        docs: List[str] = []
        metas: List[dict] = []

        for doc_id, text, meta in documents:
            for idx, chunk in enumerate(_chunk_text(text, self.settings.max_chunk_chars, self.settings.overlap_chars)):
                chunk_id = f"{doc_id}:{idx}"
                ids.append(chunk_id)
                docs.append(chunk)
                chunk_meta = dict(meta)
                chunk_meta["source_id"] = doc_id
                chunk_meta["chunk_index"] = idx
                metas.append(chunk_meta)

        if not docs:
            raise ValueError("Tidak ada konten yang dapat diindeks setelah parsing dokumen.")

        embeddings = await self.embed_texts(docs)
        filtered: List[tuple[str, List[float], dict, str]] = []
        for chunk_id, doc, emb, meta in zip(ids, docs, embeddings, metas):
            if isinstance(emb, (list, tuple)) and len(emb) > 0:
                filtered.append((chunk_id, list(emb), doc, meta))
            else:
                logger.warning("Embedding kosong diabaikan", extra={"chunk_id": chunk_id, "tenant": tenant})

        if not filtered:
            raise ValueError("Embedding service mengembalikan vektor kosong untuk seluruh dokumen.")

        f_ids, f_embeds, f_docs, f_metas = zip(*filtered)
        self.store.upsert(tenant, f_ids, f_embeds, f_docs, f_metas)
        return len(f_ids)

    async def retrieve(
        self,
        tenant: str,
        query: str,
        top_k: int,
        kb_ids: Sequence[str] | None = None,
    ) -> Tuple[List[str], List[float], List[dict]]:
        retrieval_start = time.perf_counter()
        embeddings = await self.embed_texts([query])
        docs, scores, metas = self.store.query(tenant, embeddings[0], top_k, kb_ids=kb_ids)
        retrieval_latency = time.perf_counter() - retrieval_start
        
        logger.info(
            "rag.retrieve.completed",
            tenant=tenant,
            top_k=top_k,
            results_count=len(docs),
            latency_ms=round(retrieval_latency * 1000, 2),
            query_preview=query[:50],
        )
        return docs, scores, metas

    def build_context(self, docs: Sequence[str], metas: Sequence[dict]) -> str:
        pairs = []
        remaining = self.settings.max_context_chars
        for doc, meta in zip(docs, metas):
            title = meta.get("title") or meta.get("source_id") or meta.get("id", "")
            header = f"[{title}]"
            snippet = f"{header}\n{doc.strip()}"
            if len(snippet) > remaining:
                snippet = snippet[: remaining]
            pairs.append(snippet)
            remaining -= len(snippet)
            if remaining <= 0:
                break
        return "\n\n".join(pairs)

    async def chat(
        self,
        tenant: str,
        messages: List[dict],
        *,
        top_k: int,
        temperature: float,
        max_tokens: int,
        kb_ids: Sequence[str] | None = None,
    ):
        chat_start = time.perf_counter()
        user_messages = [m["content"] for m in messages if m.get("role") == "user"]
        query_text = user_messages[-1] if user_messages else ""
        
        docs, scores, metas = await self.retrieve(tenant, query_text, top_k, kb_ids=kb_ids)
        context = self.build_context(docs, metas)
        
        logger.info(
            "rag.chat.context_built",
            tenant=tenant,
            context_len=len(context),
            docs_count=len(docs),
            max_tokens=max_tokens,
        )

        system_prompt = (
            "You are a helpful assistant. Use the provided context to answer the user. "
            "If the answer is not in the context, say you do not know. Keep answers concise. "
            "Respond directly without thinking or internal monologue. /no_think"
        )
        context_block = f"Context:\n{context}" if context else "Context: (none)"
        augmented = messages + [{"role": "system", "content": context_block}]
        final_messages = [{"role": "system", "content": system_prompt}]
        final_messages.extend(augmented)

        async def generator():
            token_count = 0
            llm_start = time.perf_counter()
            first_token_time = None
            
            async for chunk in self.ollama.chat(
                final_messages,
                stream=True,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                    ttft = first_token_time - llm_start
                    logger.info(
                        "rag.chat.first_token",
                        tenant=tenant,
                        ttft_ms=round(ttft * 1000, 2),
                    )
                token_count += 1
                yield chunk
            
            total_latency = time.perf_counter() - llm_start
            logger.info(
                "rag.chat.completed",
                tenant=tenant,
                tokens_generated=token_count,
                total_latency_ms=round(total_latency * 1000, 2),
                tokens_per_sec=round(token_count / total_latency, 2) if total_latency > 0 else 0,
            )

        return generator(), docs, scores, metas

    def delete(self, tenant: str, *, doc_id: str, kb_id: str | None = None) -> int:
        return self.store.delete(tenant, doc_id=doc_id, kb_id=kb_id)


def generate_doc_id(title: str | None = None) -> str:
    if title:
        base = title.replace(" ", "_")
        return f"{base}_{uuid.uuid4().hex[:8]}"
    return uuid.uuid4().hex
