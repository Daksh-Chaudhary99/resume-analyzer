"""Generate grounded suggestions from gaps.

Strategy by gap kind (least → most LLM involvement, because LLM involvement is
where hallucination risk lives):

* ``MISMATCHED_EQUIVALENT`` → **fully deterministic** ``SUBSTITUTE_TOOL``. The KB
  already proves interchangeability and we know both names; no LLM call, no
  hallucination surface. We rewrite the resume's tool to the JD's exact term.
* ``SEMANTIC_ONLY`` → ``RENAME_SKILL``, proposed but flagged ``conditional`` and
  routed through the entailment gate (the embedding match may be a false
  friend, so the user confirms).
* ``MISSING`` → the LLM is asked ONLY whether the resume *already implies* the
  skill (with quoted evidence). If yes → a ``conditional`` ``ADD_KEYWORD``; if
  no → no suggestion (we never fabricate experience).

Every suggestion produced here is still subject to the validation gate (P7)
before it reaches the user; this module is the *proposer*, not the authority.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from resume_analyzer.knowledge.equivalence_kb import EquivalenceKB, get_equivalence_kb
from resume_analyzer.llm.client import LLMClient, get_llm_client
from resume_analyzer.models.graphs import JDGraph, ResumeGraph
from resume_analyzer.models.suggestions import Suggestion, SuggestionType
from resume_analyzer.suggestions.gap_analysis import Gap, GapKind

_IMPLICATION_SYSTEM = """\
You check whether a resume ALREADY provides evidence for a specific skill that
is not named verbatim. You must not invent anything.

Given resume text and a target skill, decide:
- implied: true ONLY if some concrete statement in the resume logically entails
  hands-on use of the skill. General adjacency is NOT enough.
- evidence_text: the exact substring from the resume that supports it (verbatim).
  If implied is false, leave it empty.

Be conservative. When in doubt, implied = false.
"""


class _Implication(BaseModel):
    implied: bool = False
    evidence_text: str = Field(default="")


def generate_suggestions(
    resume: ResumeGraph,
    jd: JDGraph,
    gaps: list[Gap],
    *,
    kb: EquivalenceKB | None = None,
    client: LLMClient | None = None,
) -> list[Suggestion]:
    """Propose grounded suggestions for each gap (pre-validation)."""

    kb = kb or get_equivalence_kb()
    client = client or get_llm_client()

    suggestions: list[Suggestion] = []
    for gap in gaps:
        if gap.kind == GapKind.MISMATCHED_EQUIVALENT:
            s = _substitute_tool(gap)
        elif gap.kind == GapKind.SEMANTIC_ONLY:
            s = _rename_skill(gap)
        else:
            s = _maybe_add_keyword(gap, resume, client)
        if s is not None:
            suggestions.append(s)
    return suggestions


def _substitute_tool(gap: Gap) -> Suggestion | None:
    """Deterministic SUBSTITUTE_TOOL grounded in the KB equivalence."""

    if gap.matched_resume_skill is None or gap.resume_span_id is None:
        return None
    grounding = (
        f"KB:equivalence:{gap.matched_resume_skill.lower()}~{gap.jd_skill.lower()}"
    )
    return Suggestion(
        type=SuggestionType.SUBSTITUTE_TOOL,
        resume_span_id=gap.resume_span_id,
        jd_span_id=gap.jd_span_id,
        original_text=gap.matched_resume_skill,
        suggested_text=gap.jd_skill,
        grounding=grounding,
        rationale=(
            f"'{gap.matched_resume_skill}' and '{gap.jd_skill}' are interchangeable; "
            f"using the JD's exact term improves the ATS keyword match."
        ),
        conditional=False,
        estimated_score_gain=round(gap.weight * (1.0 if gap.required else 0.4), 2),
    )


def _rename_skill(gap: Gap) -> Suggestion | None:
    """RENAME_SKILL proposal for a semantic-only match (needs confirmation)."""

    if gap.matched_resume_skill is None or gap.resume_span_id is None:
        return None
    return Suggestion(
        type=SuggestionType.RENAME_SKILL,
        resume_span_id=gap.resume_span_id,
        jd_span_id=gap.jd_span_id,
        original_text=gap.matched_resume_skill,
        suggested_text=gap.jd_skill,
        grounding="semantic_similarity",
        rationale=(
            f"'{gap.matched_resume_skill}' appears related to the JD's "
            f"'{gap.jd_skill}'. If they refer to the same thing, align the wording."
        ),
        conditional=True,
        estimated_score_gain=round(gap.weight * (1.0 if gap.required else 0.4), 2),
    )


def _maybe_add_keyword(
    gap: Gap, resume: ResumeGraph, client: LLMClient
) -> Suggestion | None:
    """Probe whether the resume implies a missing skill; if so, propose adding it.

    The LLM only locates *existing* evidence; it cannot add experience. A found
    implication becomes a conditional ADD_KEYWORD whose ``resume_span_id`` points
    at the quoted evidence, so the validation gate can confirm grounding.
    """

    result = client.extract(
        response_model=_Implication,
        system=_IMPLICATION_SYSTEM,
        user=f"Target skill: {gap.jd_skill}\n\nResume:\n{_resume_text(resume)}",
    )
    if not result.implied or not result.evidence_text.strip():
        return None

    span_id = _locate_span(resume, result.evidence_text)
    if span_id is None:
        # Quoted evidence not actually in the resume → discard (hallucination).
        return None

    return Suggestion(
        type=SuggestionType.ADD_KEYWORD,
        resume_span_id=span_id,
        jd_span_id=gap.jd_span_id,
        original_text=resume.span_by_id(span_id).text,  # type: ignore[union-attr]
        suggested_text=gap.jd_skill,
        grounding="implied_evidence",
        rationale=(
            f"The resume implies '{gap.jd_skill}'. If accurate, name it explicitly "
            f"so ATS can match the keyword."
        ),
        conditional=True,
        estimated_score_gain=round(gap.weight * (1.0 if gap.required else 0.4), 2),
    )


def _resume_text(resume: ResumeGraph) -> str:
    """Reconstruct a compact resume text view from spans for LLM context."""

    return "\n".join(s.text for s in resume.spans)


def _locate_span(resume: ResumeGraph, evidence: str) -> int | None:
    """Find an existing resume span whose text contains the quoted evidence."""

    needle = evidence.strip().lower()
    for span in resume.spans:
        if needle in span.text.lower():
            return span.span_id
    return None
