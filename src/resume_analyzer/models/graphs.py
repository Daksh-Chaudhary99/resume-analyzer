"""Typed graphs extracted from the resume and the job description.

These models are the contract that decouples every downstream stage from raw
text. Nothing after extraction operates on unstructured strings; everything
operates on these graphs, which is what makes the pipeline testable and what
lets us attach *provenance* (an ``evidence_span``) to every extracted fact.
Provenance is the foundation of the anti-hallucination guarantee: a suggestion
can only reference facts that carry a real source span.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class TextSpan(BaseModel):
    """A contiguous slice of source text with character offsets.

    Offsets index into the *normalized* document text produced by ingestion, so
    a span can always be resolved back to exactly what the candidate wrote.
    """

    span_id: int = Field(..., description="Stable id, unique within a document.")
    text: str
    start: int = Field(..., ge=0, description="Inclusive start char offset.")
    end: int = Field(..., ge=0, description="Exclusive end char offset.")
    section: str = Field(default="unknown", description="Resume/JD section label.")


class SkillSource(StrEnum):
    """Where in the resume a skill was found.

    Distinguishing the source lets scoring weight *demonstrated* skills (an
    experience bullet with an outcome) above a bare token in a skills list, and
    lets the validator apply the strictest entailment check to ``INFERRED``
    skills that were implied rather than named verbatim.
    """

    SKILLS_SECTION = "skills_section"
    EXPERIENCE = "experience"
    PROJECT = "project"
    SUMMARY = "summary"
    CERTIFICATION = "certification"
    EDUCATION = "education"
    INFERRED = "inferred"


class Skill(BaseModel):
    """A single skill/tool/technology with provenance.

    ``explicit`` records whether the skill name appeared *verbatim* in the text
    (extraction) versus being implied (inference). Inferred skills may only be
    used to re-label existing evidence — never to assert experience the
    candidate did not state.
    """

    name: str
    normalized_name: str = Field(
        default="",
        description="Canonical/lemmatized form for matching (filled by scoring).",
    )
    category: str = Field(default="", description="e.g. CAD, cloud, language.")
    source: SkillSource
    section: str = Field(default="unknown")
    explicit: bool = Field(
        default=True,
        description="True if the name appeared verbatim; False if inferred.",
    )
    evidence_span_id: int = Field(
        ..., description="Id of the TextSpan this skill was drawn from."
    )
    evidence_text: str = Field(..., description="The source text proving this skill.")


class ExperienceItem(BaseModel):
    """A single role / project entry with its bullet points."""

    title: str = Field(default="")
    organization: str = Field(default="")
    duration_months: int | None = Field(default=None, ge=0)
    bullets: list[str] = Field(default_factory=list)
    bullet_span_ids: list[int] = Field(default_factory=list)


class ResumeGraph(BaseModel):
    """Structured representation of a parsed resume."""

    spans: list[TextSpan] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    summary: str = Field(default="")

    def span_by_id(self, span_id: int) -> TextSpan | None:
        """Resolve a span id to its :class:`TextSpan`, or ``None`` if missing."""

        return next((s for s in self.spans if s.span_id == span_id), None)


class JDSkill(BaseModel):
    """A skill required or preferred by the job description.

    ``weight`` encodes relative importance within its tier (required vs.
    preferred); ``required`` selects the tier. Both feed the weighted score.
    """

    name: str
    normalized_name: str = Field(default="")
    category: str = Field(default="")
    required: bool = Field(
        default=True, description="True = must-have, False = nice-to-have."
    )
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_span_id: int
    evidence_text: str


class JDGraph(BaseModel):
    """Structured representation of a parsed job description."""

    spans: list[TextSpan] = Field(default_factory=list)
    skills: list[JDSkill] = Field(default_factory=list)
    title: str = Field(default="")

    def span_by_id(self, span_id: int) -> TextSpan | None:
        """Resolve a span id to its :class:`TextSpan`, or ``None`` if missing."""

        return next((s for s in self.spans if s.span_id == span_id), None)
