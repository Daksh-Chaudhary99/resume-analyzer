"""Suggestion contracts for resume personalization.

The shape of :class:`Suggestion` is itself a guardrail: every suggestion is
*structurally required* to cite a resume span, a JD span, and a grounding
source. A suggestion that cannot fill these fields cannot be constructed, which
makes ungrounded output impossible to emit rather than merely discouraged.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SuggestionType(StrEnum):
    """The kind of edit a suggestion proposes."""

    # Rename a skill the candidate already has to match the JD's exact wording
    # (e.g. "React.js" -> "React" if the JD says "React").
    RENAME_SKILL = "rename_skill"
    # Replace a tool with an interchangeable one named in the JD
    # (e.g. "SolidWorks" -> "Autodesk Inventor"). Must be backed by the KB.
    SUBSTITUTE_TOOL = "substitute_tool"
    # Reword an experience bullet to surface JD vocabulary without changing facts.
    REWORD_BULLET = "reword_bullet"
    # Add a JD keyword that is already evidenced in the resume but not named.
    ADD_KEYWORD = "add_keyword"


class Suggestion(BaseModel):
    """A single grounded, validated personalization suggestion."""

    type: SuggestionType
    resume_span_id: int = Field(
        ..., description="Span in the resume this suggestion edits / draws from."
    )
    jd_span_id: int = Field(
        ..., description="Span in the JD that motivates this suggestion."
    )
    original_text: str = Field(..., description="Verbatim current resume text.")
    suggested_text: str = Field(..., description="Proposed replacement / addition.")
    grounding: str = Field(
        ...,
        description="Provenance of the change, e.g. 'KB:cad_equiv:solidworks~inventor' "
        "or 'verbatim_evidence'.",
    )
    rationale: str = Field(..., description="Why this improves JD relevance.")
    # When a suggestion is implied rather than entailed (e.g. 'built CI/CD' →
    # 'mention Jenkins *if* you used it'), it is surfaced as a prompt to the
    # user, never as an asserted fact.
    conditional: bool = Field(
        default=False,
        description="True if the user must confirm a fact before applying.",
    )
    estimated_score_gain: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Approx. point gain if applied."
    )
