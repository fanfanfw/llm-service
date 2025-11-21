from __future__ import annotations

import os
import re
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import chromadb
from chromadb.api.models.Collection import Collection

from .config import Settings


def _sanitize_collection(name: str, prefix: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
    return f"{prefix}_{safe}"


class VectorStore:
    def __init__(self, settings: Settings) -> None:
        os.makedirs(settings.chroma_path, exist_ok=True)
        self.settings = settings
        self.client = chromadb.PersistentClient(path=settings.chroma_path)

    def get_collection(self, tenant: str) -> Collection:
        name = _sanitize_collection(tenant, self.settings.collection_prefix)
        return self.client.get_or_create_collection(name=name)

    def upsert(
        self,
        tenant: str,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Optional[Sequence[dict]] = None,
    ) -> None:
        collection = self.get_collection(tenant)
        normalized_meta: Optional[List[dict]] = None
        if metadatas is not None:
            normalized_meta = [dict(meta) for meta in metadatas]
        collection.upsert(ids=list(ids), embeddings=list(embeddings), documents=list(documents), metadatas=normalized_meta)

    def query(
        self,
        tenant: str,
        query_embedding: Sequence[float],
        top_k: int,
        kb_ids: Sequence[str] | None = None,
    ) -> Tuple[List[str], List[float], List[dict]]:
        collection = self.get_collection(tenant)
        where = None
        if kb_ids:
            normalized = [kb_id for kb_id in kb_ids if kb_id]
            if normalized:
                unique = list(dict.fromkeys(normalized))
                if len(unique) == 1:
                    where = {"kb_id": unique[0]}
                else:
                    where = {"kb_id": {"$in": unique}}
        result = collection.query(query_embeddings=[list(query_embedding)], n_results=top_k, where=where)
        docs = result.get("documents", [[]])[0]
        scores = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        ids = result.get("ids", [[]])[0]
        merged_meta: List[dict] = []
        for doc_id, meta in zip(ids, metadatas):
            meta = meta or {}
            meta.setdefault("id", doc_id)
            merged_meta.append(meta)
        return docs, scores, merged_meta

    def delete(
        self,
        tenant: str,
        *,
        doc_id: str,
        kb_id: str | None = None,
    ) -> int:
        collection = self.get_collection(tenant)
        where: dict[str, Any] = {"source_id": doc_id}
        if kb_id:
            where["kb_id"] = kb_id
        existing = collection.get(where=where, include=[])
        count = len(existing.get("ids", [])) if isinstance(existing, dict) else 0
        collection.delete(where=where)
        return count
