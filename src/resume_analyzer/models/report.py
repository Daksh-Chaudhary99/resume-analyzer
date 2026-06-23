"""Scoring and final report contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from resume_analyzer.models.suggestions import Suggestion


class MatchLevel(StrEnum):
    """How a JD skill was satisfied by the resume.

    Ordered from strongest to weakest evidence. The level both explains the
    score and drives gap-bucketing for suggestions.
    """

    EXACT = "exact"  # verbatim / lemmatized keyword match
    EQUIVALENT = "equivalent"  # interchangeable tool via knowledge base
    SEMANTIC = "semantic"  # embedding similarity only (capped contribution)
    MISSING = "missing"  # no evidence at all


class SkillMatch(BaseModel):
    """The per-JD-skill outcome of the deterministic matcher."""

    jd_skill: str
    required: bool
    weight: float
    level: MatchLevel
    score: float = Field(..., ge=0.0, le=1.0, description="Match strength m_i.")
    matched_resume_skill: str | None = Field(default=None)
    detail: str = Field(default="", description="Human-readable explanation.")


class ScoreBreakdown(BaseModel):
    """Explainable decomposition of the final relevance score.

    Keeping the breakdown (not just the scalar) is what makes the score
    defensible: every contribution can be traced to a specific JD skill and
    match level.
    """

    overall: float = Field(..., ge=0.0, le=10.0, description="Final X.X / 10 score.")
    required_coverage: float = Field(..., ge=0.0, le=1.0)
    preferred_coverage: float = Field(..., ge=0.0, le=1.0)
    matches: list[SkillMatch] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    """The top-level result returned by the pipeline."""

    score: ScoreBreakdown
    suggestions: list[Suggestion] = Field(default_factory=list)
    projected_score: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description="Estimated score if all suggestions are applied.",
    )
    warnings: list[str] = Field(default_factory=list)
