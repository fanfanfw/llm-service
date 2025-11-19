from __future__ import annotations

import os
import re
from typing import Iterable, List, Optional, Sequence, Tuple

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
        collection.upsert(ids=list(ids), embeddings=list(embeddings), documents=list(documents), metadatas=metadatas)

    def query(
        self,
        tenant: str,
        query_embedding: Sequence[float],
        top_k: int,
    ) -> Tuple[List[str], List[float], List[dict]]:
        collection = self.get_collection(tenant)
        result = collection.query(query_embeddings=[list(query_embedding)], n_results=top_k)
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
