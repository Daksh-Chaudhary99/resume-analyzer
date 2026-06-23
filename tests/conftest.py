"""Shared test fixtures and graph builders.

These helpers construct typed graphs directly so the deterministic stages
(scoring, matching, gap analysis, validation) can be tested without any LLM or
network access — which is exactly what makes the score golden-testable.
"""

from __future__ import annotations

from resume_analyzer.models.graphs import (
    JDGraph,
    JDSkill,
    ResumeGraph,
    Skill,
    SkillSource,
    TextSpan,
)


def make_resume(skills: list[tuple[str, str]]) -> ResumeGraph:
    """Build a ResumeGraph from ``(skill_name, evidence_text)`` pairs."""

    spans: list[TextSpan] = []
    skill_models: list[Skill] = []
    for i, (name, evidence) in enumerate(skills):
        spans.append(
            TextSpan(span_id=i, text=evidence, start=0, end=len(evidence), section="skills")
        )
        skill_models.append(
            Skill(
                name=name,
                source=SkillSource.SKILLS_SECTION,
                section="skills",
                explicit=True,
                evidence_span_id=i,
                evidence_text=evidence,
            )
        )
    return ResumeGraph(spans=spans, skills=skill_models)


def make_jd(skills: list[tuple[str, bool, float]]) -> JDGraph:
    """Build a JDGraph from ``(skill_name, required, weight)`` tuples."""

    spans: list[TextSpan] = []
    jd_skills: list[JDSkill] = []
    for i, (name, required, weight) in enumerate(skills):
        evidence = f"Experience with {name}"
        spans.append(
            TextSpan(span_id=i, text=evidence, start=0, end=len(evidence), section="req")
        )
        jd_skills.append(
            JDSkill(
                name=name,
                required=required,
                weight=weight,
                evidence_span_id=i,
                evidence_text=evidence,
            )
        )
    return JDGraph(spans=spans, skills=jd_skills)
