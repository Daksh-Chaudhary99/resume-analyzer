"""Thin client wrapper around OpenAI-compatible endpoints (self-hosted on Modal).

Why per-role clients
--------------------
Each model role — chat (generator), verifier, embeddings — is a *separate* vLLM
deployment with its own URL. We lazily build and cache one OpenAI client per
base URL, sharing the Modal proxy-auth headers. Roles that point at the same URL
reuse a client.

Why ``instructor`` + JSON mode
------------------------------
``instructor`` patches the client to accept a Pydantic ``response_model``: it
injects the schema, parses + validates the completion, and *retries* with the
validation error fed back on failure — turning "usually valid JSON" into "a typed
object or an exception". We select ``Mode.JSON`` rather than tool-calling because
it is the most portable across self-hosted open models (vLLM serves
``response_format`` JSON reliably without per-model tool-call-parser setup).

The verifier role is a *different* model from the generator so the entailment
gate does not simply rubber-stamp the generator's mistakes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

import instructor
import numpy as np
from openai import OpenAI
from pydantic import BaseModel

from resume_analyzer.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Wraps chat (structured), verification, and embedding calls."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._headers = self._settings.proxy_auth_headers or None
        # base_url -> (raw OpenAI client, instructor-patched client)
        self._clients: dict[str, tuple[OpenAI, instructor.Instructor]] = {}

    def _for(self, base_url: str) -> tuple[OpenAI, instructor.Instructor]:
        """Return (and cache) the client pair for a given endpoint URL."""

        if base_url not in self._clients:
            raw = OpenAI(
                api_key=self._settings.llm_api_key or "modal",
                base_url=base_url,
                default_headers=self._headers,
            )
            structured = instructor.from_openai(raw, mode=instructor.Mode.JSON)
            self._clients[base_url] = (raw, structured)
        return self._clients[base_url]

    def extract(
        self,
        *,
        response_model: type[T],
        system: str,
        user: str,
        use_verifier_model: bool = False,
        max_retries: int = 2,
    ) -> T:
        """Run a structured completion validated against ``response_model``.

        ``instructor`` retries up to ``max_retries`` times, appending the
        Pydantic validation error so the model can self-correct.
        """

        if use_verifier_model:
            base_url = self._settings.verifier_base_url
            model = self._settings.verifier_model
        else:
            base_url = self._settings.chat_base_url
            model = self._settings.chat_model

        _, structured = self._for(base_url)
        return structured.chat.completions.create(
            model=model,
            response_model=response_model,
            max_retries=max_retries,
            temperature=self._settings.llm_temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts; returns an ``(n, d)`` float32 matrix.

        Batching amortizes request overhead — embedding N strings in one call is
        far cheaper than N calls. Empty input short-circuits to avoid a needless
        round trip.
        """

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        raw, _ = self._for(self._settings.embedding_base_url)
        response = raw.embeddings.create(
            model=self._settings.embedding_model,
            input=texts,
        )
        return np.array([item.embedding for item in response.data], dtype=np.float32)


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Return a cached singleton :class:`LLMClient`."""

    return LLMClient()
