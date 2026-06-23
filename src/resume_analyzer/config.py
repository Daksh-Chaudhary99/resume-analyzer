"""Application configuration.

All runtime configuration is centralized here and loaded from the environment
(or a local ``.env`` file) via ``pydantic-settings``. Centralizing config keeps
secrets out of code and gives every module a single, typed source of truth.

Provider-neutral by design
--------------------------
The pipeline talks to any OpenAI-compatible endpoint. When self-hosting on Modal
each role (chat, verifier, embeddings) is a *separate* vLLM deployment with its
own URL, so the three roles carry independent ``*_base_url`` + ``*_model``
settings rather than sharing one. Auth to Modal proxy-protected endpoints is via
the ``Modal-Key`` / ``Modal-Secret`` headers, supplied here.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings sourced from env vars / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI-compatible API auth ---
    # The OpenAI SDK requires a non-empty key even when the endpoint ignores it.
    llm_api_key: str = Field(default="modal", description="Bearer key for the SDK.")
    # Modal proxy-auth credentials (sent as headers) for protected web endpoints.
    modal_key: str = Field(default="", description="Modal-Key proxy-auth token id.")
    modal_secret: str = Field(default="", description="Modal-Secret proxy-auth token.")

    # --- Chat / generation endpoint ---
    chat_base_url: str = Field(
        default="http://localhost:8000/v1",
        description="OpenAI-compatible base URL for the generator model.",
    )
    chat_model: str = Field(default="Qwen/Qwen2.5-7B-Instruct")

    # --- Verifier endpoint (a DIFFERENT model, for entailment independence) ---
    verifier_base_url: str = Field(
        default="http://localhost:8001/v1",
        description="OpenAI-compatible base URL for the verifier model.",
    )
    verifier_model: str = Field(default="microsoft/Phi-3.5-mini-instruct")

    # --- Embedding endpoint ---
    embedding_base_url: str = Field(
        default="http://localhost:8002/v1",
        description="OpenAI-compatible base URL for the embedding model.",
    )
    embedding_model: str = Field(default="BAAI/bge-base-en-v1.5")

    # --- Pipeline tuning ---
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # A pure-semantic (embedding-only) match contributes at most this much, because
    # high cosine similarity does not guarantee an ATS keyword hit.
    semantic_match_cap: float = Field(default=0.6, ge=0.0, le=1.0)
    # Weight applied to "preferred"/nice-to-have JD skills relative to required ones.
    preferred_skill_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    # Minimum confidence for a tool-equivalence to be usable in scoring/suggestions.
    equivalence_min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    # Reject-and-regenerate budget for the suggestion validation gate.
    max_suggestion_retries: int = Field(default=2, ge=0)

    @property
    def proxy_auth_headers(self) -> dict[str, str]:
        """Modal proxy-auth headers, or empty if the endpoints are public."""

        if self.modal_key and self.modal_secret:
            return {"Modal-Key": self.modal_key, "Modal-Secret": self.modal_secret}
        return {}

    @model_validator(mode="after")
    def _verifier_should_differ(self) -> Settings:
        # Not fatal, but the entailment gate's independence guarantee weakens if
        # the verifier shares the generator's model. Surface it loudly.
        if self.verifier_model == self.chat_model:
            import warnings

            warnings.warn(
                "verifier_model equals chat_model; entailment checks lose "
                "independence from the generator.",
                stacklevel=2,
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of :class:`Settings`.

    ``lru_cache`` ensures the ``.env`` file and environment are parsed once per
    process rather than on every access.
    """

    return Settings()
