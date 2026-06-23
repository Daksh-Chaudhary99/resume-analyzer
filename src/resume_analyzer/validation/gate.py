"""The validation gate: the final authority before a suggestion is emitted.

A suggestion must pass, in order:

1. **Provenance** — its ``resume_span_id`` and ``jd_span_id`` must resolve to
   real spans. A dangling reference means the proposer invented it.
2. **Equivalence (for SUBSTITUTE_TOOL)** — the (from, to) pair must exist in the
   KB above the confidence threshold. Stops bogus substitutions.
3. **Entailment (for fact-asserting edits)** — for RENAME_SKILL / ADD_KEYWORD /
   REWORD_BULLET, the resume span must *entail* the asserted claim. An
   ``entailment`` verdict lets us drop the ``conditional`` flag (high
   confidence); ``neutral`` keeps it conditional (user confirms);
   ``contradiction`` rejects outright.

Independence is the point: the proposer cannot grade its own homework — the
gate uses deterministic checks plus a *different* model for entailment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from resume_analyzer.config import get_settings
from resume_analyzer.knowledge.equivalence_kb import EquivalenceKB, get_equivalence_kb
from resume_analyzer.models.graphs import JDGraph, ResumeGraph
from resume_analyzer.models.suggestions import Suggestion, SuggestionType
from resume_analyzer.validation.nli import (
    EntailmentLabel,
    EntailmentVerifier,
    get_entailment_verifier,
)

_FACT_ASSERTING = {
    SuggestionType.RENAME_SKILL,
    SuggestionType.ADD_KEYWORD,
    SuggestionType.REWORD_BULLET,
}


@dataclass
class ValidationResult:
    """Outcome of running the gate over a batch of suggestions."""

    accepted: list[Suggestion] = field(default_factory=list)
    rejected: list[tuple[Suggestion, str]] = field(default_factory=list)


def validate_suggestions(
    suggestions: list[Suggestion],
    resume: ResumeGraph,
    jd: JDGraph,
    *,
    kb: EquivalenceKB | None = None,
    verifier: EntailmentVerifier | None = None,
) -> ValidationResult:
    """Filter and harden suggestions; return accepted + rejected-with-reason."""

    settings = get_settings()
    kb = kb or get_equivalence_kb()
    verifier = verifier or get_entailment_verifier()
    result = ValidationResult()

    for s in suggestions:
        # 1) Provenance.
        if resume.span_by_id(s.resume_span_id) is None:
            result.rejected.append((s, "resume_span_id does not resolve"))
            continue
        if jd.span_by_id(s.jd_span_id) is None:
            result.rejected.append((s, "jd_span_id does not resolve"))
            continue

        # 2) Equivalence check for tool substitution.
        if s.type == SuggestionType.SUBSTITUTE_TOOL:
            ok, conf = kb.are_equivalent(s.original_text, s.suggested_text)
            if not ok or conf < settings.equivalence_min_confidence:
                result.rejected.append((s, "substitution not backed by KB"))
                continue

        # 3) Entailment for fact-asserting edits.
        if s.type in _FACT_ASSERTING:
            premise = resume.span_by_id(s.resume_span_id).text  # type: ignore[union-attr]
            hypothesis = _claim_for(s)
            verdict = verifier.verify(premise, hypothesis)
            if verdict.label == EntailmentLabel.CONTRADICTION:
                result.rejected.append((s, "contradicted by resume evidence"))
                continue
            # Entailed → safe to assert; neutral → keep as conditional prompt.
            s = s.model_copy(
                update={"conditional": verdict.label != EntailmentLabel.ENTAILMENT}
            )

        result.accepted.append(s)

    return result


def _claim_for(s: Suggestion) -> str:
    """Render the factual claim a suggestion asserts, for entailment testing."""

    if s.type == SuggestionType.ADD_KEYWORD:
        return f"The candidate has hands-on experience with {s.suggested_text}."
    if s.type == SuggestionType.RENAME_SKILL:
        return (
            f"'{s.original_text}' and '{s.suggested_text}' refer to the same "
            f"skill the candidate has."
        )
    # REWORD_BULLET: the rewritten text must remain true given the original.
    return s.suggested_text
