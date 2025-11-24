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
        vectors: List[List[float]] = []
        for text in texts:
            payload = {"model": self.settings.embedding_model, "prompt": text}
            if self.settings.keep_alive is not None:
                payload["keep_alive"] = self.settings.keep_alive
            resp = await self._client.post("/api/embeddings", json=payload)
            resp.raise_for_status()
            data = resp.json()
            vector = data.get("embedding")
            if vector is None:
                vector = data.get("data", [{}])[0].get("embedding")
            if not isinstance(vector, list):
                raise RuntimeError(f"invalid embedding response: {data}")
            vectors.append(vector)
        return vectors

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
        if self.settings.keep_alive is not None:
            payload["keep_alive"] = self.settings.keep_alive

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
