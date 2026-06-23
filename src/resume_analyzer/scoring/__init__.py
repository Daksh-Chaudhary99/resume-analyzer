"""Deterministic matching and scoring engine."""

from resume_analyzer.scoring.embeddings import EmbeddingProvider, get_embedding_provider
from resume_analyzer.scoring.matcher import build_match_matrix
from resume_analyzer.scoring.scorer import score_resume

__all__ = [
    "EmbeddingProvider",
    "get_embedding_provider",
    "build_match_matrix",
    "score_resume",
]
