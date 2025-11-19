from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

from prometheus_client import Counter, Histogram

EMBED_REQUESTS = Counter("llm_embed_requests_total", "Number of embedding requests", labelnames=("tenant",))
INGEST_REQUESTS = Counter("llm_ingest_requests_total", "Number of ingest requests", labelnames=("tenant",))
QUERY_REQUESTS = Counter("llm_query_requests_total", "Number of query requests", labelnames=("tenant",))
CHAT_REQUESTS = Counter("llm_chat_requests_total", "Number of chat requests", labelnames=("tenant",))

EMBED_LATENCY = Histogram(
    "llm_embed_latency_seconds",
    "Embedding latency",
    buckets=(0.05, 0.1, 0.2, 0.5, 1, 2, 4),
)
CHAT_LATENCY = Histogram(
    "llm_chat_latency_seconds",
    "LLM generation latency",
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)


@contextmanager
def track_latency(histogram: Histogram):
    start = perf_counter()
    try:
        yield
    finally:
        histogram.observe(perf_counter() - start)
