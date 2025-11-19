from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Dict, Iterable, List, Optional

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=30.0)

    async def embed(self, texts: Iterable[str]) -> List[List[float]]:
        payload = {"model": self.settings.embedding_model, "input": list(texts)}
        resp = await self._client.post("/api/embeddings", json=payload)
        resp.raise_for_status()
        data = resp.json()
        vectors = data.get("embeddings") or data.get("data")
        if not isinstance(vectors, list):
            raise RuntimeError("invalid embedding response")
        return vectors  # type: ignore[return-value]

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        stream: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        payload: Dict[str, object] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["num_predict"] = max_tokens

        if stream:
            async with self._client.stream("POST", "/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = data.get("message", {}).get("content")
                    if content:
                        yield content
        else:
            resp = await self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("message", {}).get("content", "")
            yield content

    async def close(self) -> None:
        await self._client.aclose()
