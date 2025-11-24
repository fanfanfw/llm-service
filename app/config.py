from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LLM_SERVICE_", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b"
    embedding_model: str = "qwen3-embedding:4b"
    chroma_path: str = "./chroma_data"
    collection_prefix: str = "tenant"
    default_top_k: int = 5
    max_chunk_chars: int = 800
    overlap_chars: int = 120
    max_context_chars: int = 8000
    default_temperature: float = 0.7
    default_max_tokens: int = 512
    metrics_endpoint_enabled: bool = True
    auth_token: Optional[str] = None
    log_level: str = "INFO"
    warmup_on_start: bool = True
    warmup_prompt: str = "warmup"
    keep_alive: str | int | None = -1


@lru_cache
def get_settings() -> Settings:
    return Settings()
