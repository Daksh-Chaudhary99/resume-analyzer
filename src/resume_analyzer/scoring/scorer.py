"""Aggregate the match matrix into an explainable X.X / 10 score.

    score = 10 * ( Σ_required w_i m_i + λ Σ_preferred w_j m_j )
                / ( Σ_required w_i      + λ Σ_preferred w_j )

where ``λ = settings.preferred_skill_weight`` down-weights nice-to-have skills
relative to must-haves. The function is a pure reduction over the match matrix —
no LLM, no randomness — so the same inputs always yield the same score. That
reproducibility is what makes the number defensible and golden-testable.
"""

from __future__ import annotations

from resume_analyzer.config import get_settings
from resume_analyzer.models.graphs import JDGraph, ResumeGraph
from resume_analyzer.models.report import ScoreBreakdown, SkillMatch
from resume_analyzer.scoring.embeddings import EmbeddingProvider
from resume_analyzer.scoring.matcher import build_match_matrix


def _coverage(matches: list[SkillMatch], *, required: bool) -> float:
    """Weighted coverage ratio for one tier (required or preferred)."""

    tier = [m for m in matches if m.required is required]
    denom = sum(m.weight for m in tier)
    if denom == 0.0:
        return 0.0
    return sum(m.weight * m.score for m in tier) / denom


def score_resume(
    resume: ResumeGraph,
    jd: JDGraph,
    *,
    embedder: EmbeddingProvider | None = None,
) -> ScoreBreakdown:
    """Compute the full :class:`ScoreBreakdown` for a resume against a JD."""

    settings = get_settings()
    matches = build_match_matrix(resume, jd, embedder=embedder)

    required = [m for m in matches if m.required]
    preferred = [m for m in matches if not m.required]
    lam = settings.preferred_skill_weight

    num = sum(m.weight * m.score for m in required) + lam * sum(
        m.weight * m.score for m in preferred
    )
    den = sum(m.weight for m in required) + lam * sum(m.weight for m in preferred)
    overall = 10.0 * (num / den) if den > 0.0 else 0.0

    return ScoreBreakdown(
        overall=round(overall, 1),
        required_coverage=round(_coverage(matches, required=True), 4),
        preferred_coverage=round(_coverage(matches, required=False), 4),
        matches=matches,
    )
