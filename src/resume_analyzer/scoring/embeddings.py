"""Embedding provider with content-hash caching.

Embeddings are pure functions of their input text, so we memoize by a hash of
the (normalized) string. This avoids re-paying network/cost for the many
repeated skill tokens that occur across a resume and JD, and makes scoring
runs that touch the same vocabulary much cheaper.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

from resume_analyzer.llm.client import LLMClient, get_llm_client


def _key(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


class EmbeddingProvider:
    """Caches embeddings by content hash; batches cache misses in one call."""

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or get_llm_client()
        self._cache: dict[str, np.ndarray] = {}

    def embed_many(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Return a ``{text: vector}`` map, computing only cache misses.

        The single batched ``embed`` call for all misses is the key cost lever:
        one request for K new strings instead of K requests.
        """

        result: dict[str, np.ndarray] = {}
        misses: list[str] = []
        for t in texts:
            k = _key(t)
            cached = self._cache.get(k)
            if cached is not None:
                result[t] = cached
            else:
                misses.append(t)

        if misses:
            vectors = self._client.embed(misses)
            for t, vec in zip(misses, vectors, strict=True):
                self._cache[_key(t)] = vec
                result[t] = vec
        return result

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity in [-1, 1]; 0 if either vector is degenerate."""

        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Return a cached singleton :class:`EmbeddingProvider`."""

    return EmbeddingProvider()
