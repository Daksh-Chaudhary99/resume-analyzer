"""LLM access layer (Nebius via OpenAI-compatible API)."""

from resume_analyzer.llm.client import LLMClient, get_llm_client

__all__ = ["LLMClient", "get_llm_client"]
