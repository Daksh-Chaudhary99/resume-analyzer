"""Bucket the match matrix into actionable gaps.

This is a deterministic projection of the scoring output onto suggestion
*opportunities*. The LLM never decides what the gaps are; it only (later, and
only for some kinds) helps phrase the fix. Each gap kind maps to a bounded set
of safe edits:

* ``MISMATCHED_EQUIVALENT`` (JD skill satisfied via an interchangeable tool):
  the resume already proves the capability under a different name → suggest
  renaming to the JD's exact wording to win the ATS keyword match.
* ``SEMANTIC_ONLY`` (matched by embedding similarity only): the resume likely
  refers to the same thing in different words → propose aligning vocabulary,
  but require entailment before asserting it.
* ``MISSING`` (no evidence): we must NOT fabricate. We only probe whether the
  resume *implies* it elsewhere; if not, it is reported as a genuine gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from resume_analyzer.models.graphs import JDGraph, ResumeGraph
from resume_analyzer.models.report import MatchLevel, SkillMatch


class GapKind(StrEnum):
    MISMATCHED_EQUIVALENT = "mismatched_equivalent"
    SEMANTIC_ONLY = "semantic_only"
    MISSING = "missing"


@dataclass(frozen=True)
class Gap:
    """One actionable gap derived from a JD skill's match outcome."""

    kind: GapKind
    jd_skill: str
    jd_span_id: int
    matched_resume_skill: str | None
    resume_span_id: int | None
    weight: float
    required: bool


def _jd_span_id(jd: JDGraph, skill_name: str) -> int | None:
    return next(
        (s.evidence_span_id for s in jd.skills if s.name == skill_name), None
    )


def _resume_span_id(resume: ResumeGraph, skill_name: str | None) -> int | None:
    if skill_name is None:
        return None
    return next(
        (s.evidence_span_id for s in resume.skills if s.name == skill_name), None
    )


def analyze_gaps(
    resume: ResumeGraph, jd: JDGraph, matches: list[SkillMatch]
) -> list[Gap]:
    """Project the match matrix onto a prioritized list of gaps.

    Exact matches are skipped (nothing to improve). Results are ordered by
    impact (required first, then weight) so the most score-moving fixes surface
    at the top.
    """

    gaps: list[Gap] = []
    for m in matches:
        if m.level == MatchLevel.EXACT:
            continue
        kind = {
            MatchLevel.EQUIVALENT: GapKind.MISMATCHED_EQUIVALENT,
            MatchLevel.SEMANTIC: GapKind.SEMANTIC_ONLY,
            MatchLevel.MISSING: GapKind.MISSING,
        }[m.level]
        jd_sid = _jd_span_id(jd, m.jd_skill)
        if jd_sid is None:
            continue
        gaps.append(
            Gap(
                kind=kind,
                jd_skill=m.jd_skill,
                jd_span_id=jd_sid,
                matched_resume_skill=m.matched_resume_skill,
                resume_span_id=_resume_span_id(resume, m.matched_resume_skill),
                weight=m.weight,
                required=m.required,
            )
        )

    gaps.sort(key=lambda g: (not g.required, -g.weight))
    return gaps
