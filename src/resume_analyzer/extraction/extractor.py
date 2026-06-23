"""LLM structured extraction → typed graphs with deterministic spans.

The LLM emits *evidence text* but never character offsets — models are
unreliable at counting characters. We locate each evidence string in the
normalized document ourselves (``str.find``) and assign stable span ids. This
gives us trustworthy provenance: a span always maps to real source text, and
any item whose evidence cannot be located is dropped (it was hallucinated).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from resume_analyzer.extraction.gazetteer import get_skill_gazetteer
from resume_analyzer.extraction.prompts import (
    JD_EXTRACTION_SYSTEM,
    RESUME_EXTRACTION_SYSTEM,
)
from resume_analyzer.knowledge.equivalence_kb import get_equivalence_kb
from resume_analyzer.llm.client import LLMClient, get_llm_client
from resume_analyzer.models.graphs import (
    ExperienceItem,
    JDGraph,
    JDSkill,
    ResumeGraph,
    Skill,
    SkillSource,
    TextSpan,
)

# --- Raw LLM response models (no span ids; offsets assigned post-hoc) ---


class _RawSkill(BaseModel):
    name: str
    category: str = ""
    source: SkillSource = SkillSource.SKILLS_SECTION
    explicit: bool = True
    evidence_text: str


class _RawExperience(BaseModel):
    title: str = ""
    organization: str = ""
    duration_months: int | None = None
    bullets: list[str] = Field(default_factory=list)


class _RawResume(BaseModel):
    summary: str = ""
    skills: list[_RawSkill] = Field(default_factory=list)
    experience: list[_RawExperience] = Field(default_factory=list)


class _RawJDSkill(BaseModel):
    name: str
    category: str = ""
    required: bool = True
    weight: float = 1.0
    evidence_text: str


class _RawJD(BaseModel):
    title: str = ""
    skills: list[_RawJDSkill] = Field(default_factory=list)


class _SpanAllocator:
    """Assigns stable span ids and resolves evidence text to char offsets.

    Re-uses a span when the same evidence text is requested twice so identical
    evidence shares one provenance id.
    """

    def __init__(self, document_text: str) -> None:
        self._text = document_text
        self._spans: list[TextSpan] = []
        self._by_text: dict[str, int] = {}
        self._next_id = 0

    def allocate(self, evidence_text: str, section: str) -> int | None:
        """Return a span id for ``evidence_text``, or ``None`` if not found.

        ``None`` means the evidence does not appear in the source — i.e. the LLM
        fabricated it — and the caller should drop the associated item.
        """

        evidence = evidence_text.strip()
        if not evidence:
            return None
        if evidence in self._by_text:
            return self._by_text[evidence]
        start = self._text.find(evidence)
        if start == -1:
            # Retry case-insensitively as a tolerance for minor casing drift.
            start = self._text.lower().find(evidence.lower())
            if start == -1:
                return None
        span_id = self._next_id
        self._next_id += 1
        self._spans.append(
            TextSpan(
                span_id=span_id,
                text=self._text[start : start + len(evidence)],
                start=start,
                end=start + len(evidence),
                section=section,
            )
        )
        self._by_text[evidence] = span_id
        return span_id

    def allocate_at(self, start: int, end: int, section: str) -> int:
        """Allocate a span at known character offsets (used by the gazetteer).

        Unlike :meth:`allocate`, the offsets are already trusted, so there is no
        failure mode — the span always exists. Identical text reuses its span id.
        """

        text = self._text[start:end]
        if text in self._by_text:
            return self._by_text[text]
        span_id = self._next_id
        self._next_id += 1
        self._spans.append(
            TextSpan(span_id=span_id, text=text, start=start, end=end, section=section)
        )
        self._by_text[text] = span_id
        return span_id

    @property
    def spans(self) -> list[TextSpan]:
        return self._spans



def extract_resume_graph(text: str, client: LLMClient | None = None) -> ResumeGraph:
    """Extract a :class:`ResumeGraph` from normalized resume text."""

    client = client or get_llm_client()
    raw = client.extract(
        response_model=_RawResume,
        system=RESUME_EXTRACTION_SYSTEM,
        user=text,
    )

    allocator = _SpanAllocator(text)
    skills: list[Skill] = []
    for rs in raw.skills:
        span_id = allocator.allocate(rs.evidence_text, rs.source.value)
        if span_id is None:
            # Evidence not found in source → drop (treat as hallucination).
            continue
        skills.append(
            Skill(
                name=rs.name,
                category=rs.category,
                source=rs.source,
                section=rs.source.value,
                explicit=rs.explicit,
                evidence_span_id=span_id,
                evidence_text=allocator.spans[span_id].text,
            )
        )

    experience: list[ExperienceItem] = []
    for re_item in raw.experience:
        bullet_span_ids: list[int] = []
        for bullet in re_item.bullets:
            sid = allocator.allocate(bullet, "experience")
            if sid is not None:
                bullet_span_ids.append(sid)
        experience.append(
            ExperienceItem(
                title=re_item.title,
                organization=re_item.organization,
                duration_months=re_item.duration_months,
                bullets=re_item.bullets,
                bullet_span_ids=bullet_span_ids,
            )
        )

    _merge_gazetteer_skills(text, skills, allocator)

    return ResumeGraph(
        spans=allocator.spans,
        skills=skills,
        experience=experience,
        summary=raw.summary,
    )


def extract_jd_graph(text: str, client: LLMClient | None = None) -> JDGraph:
    """Extract a :class:`JDGraph` from normalized job-description text."""

    client = client or get_llm_client()
    raw = client.extract(
        response_model=_RawJD,
        system=JD_EXTRACTION_SYSTEM,
        user=text,
    )

    allocator = _SpanAllocator(text)
    skills: list[JDSkill] = []
    for rs in raw.skills:
        span_id = allocator.allocate(rs.evidence_text, "requirements")
        if span_id is None:
            continue
        skills.append(
            JDSkill(
                name=rs.name,
                category=rs.category,
                required=rs.required,
                weight=max(0.0, min(1.0, rs.weight)),
                evidence_span_id=span_id,
                evidence_text=allocator.spans[span_id].text,
            )
        )

    return JDGraph(spans=allocator.spans, skills=skills, title=raw.title)


def _merge_gazetteer_skills(
    text: str, skills: list[Skill], allocator: _SpanAllocator
) -> None:
    """Union deterministic gazetteer hits into the LLM-extracted skills in place.

    Dedup is by KB-canonical name (lowercased), so "k8s" found by the gazetteer
    will not be added if the LLM already produced "Kubernetes". Newly added
    skills are flagged ``explicit=True`` (verbatim match) with their own span,
    so they carry the same provenance guarantee as LLM-extracted ones.
    """

    kb = get_equivalence_kb()
    gazetteer = get_skill_gazetteer()
    seen = {kb.canonicalize(s.name).lower() for s in skills}

    for hit in gazetteer.find(text):
        key = kb.canonicalize(hit.name).lower()
        if key in seen:
            continue
        seen.add(key)
        span_id = allocator.allocate_at(hit.start, hit.end, "gazetteer")
        skills.append(
            Skill(
                name=hit.name,
                category=hit.category,
                source=SkillSource.SKILLS_SECTION,
                section="gazetteer",
                explicit=True,
                evidence_span_id=span_id,
                evidence_text=hit.matched_text,
            )
        )

