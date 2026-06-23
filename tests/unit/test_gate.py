"""Tests for the validation gate: provenance, equivalence, entailment."""

from __future__ import annotations

from conftest import make_jd, make_resume
from resume_analyzer.models.suggestions import Suggestion, SuggestionType
from resume_analyzer.validation.gate import validate_suggestions
from resume_analyzer.validation.nli import EntailmentLabel, EntailmentVerdict


class FakeVerifier:
    """Deterministic stand-in for the entailment verifier."""

    def __init__(self, label: EntailmentLabel) -> None:
        self._label = label

    def verify(self, premise: str, hypothesis: str) -> EntailmentVerdict:
        return EntailmentVerdict(label=self._label, confidence=1.0)


def _resume_jd():
    resume = make_resume([("SolidWorks", "Designed fixtures in SolidWorks")])
    jd = make_jd([("Autodesk Inventor", True, 1.0)])
    return resume, jd


def test_rejects_dangling_resume_span() -> None:
    resume, jd = _resume_jd()
    bad = Suggestion(
        type=SuggestionType.SUBSTITUTE_TOOL,
        resume_span_id=999,  # does not exist
        jd_span_id=0,
        original_text="SolidWorks",
        suggested_text="Autodesk Inventor",
        grounding="KB:equivalence:solidworks~inventor",
        rationale="x",
    )
    entail = FakeVerifier(EntailmentLabel.ENTAILMENT)
    result = validate_suggestions([bad], resume, jd, verifier=entail)
    assert not result.accepted
    assert "resume_span_id" in result.rejected[0][1]


def test_rejects_substitution_not_in_kb() -> None:
    resume, jd = _resume_jd()
    bad = Suggestion(
        type=SuggestionType.SUBSTITUTE_TOOL,
        resume_span_id=0,
        jd_span_id=0,
        original_text="SolidWorks",
        suggested_text="Photoshop",  # not interchangeable
        grounding="bogus",
        rationale="x",
    )
    entail = FakeVerifier(EntailmentLabel.ENTAILMENT)
    result = validate_suggestions([bad], resume, jd, verifier=entail)
    assert not result.accepted
    assert "KB" in result.rejected[0][1]


def test_valid_substitution_accepted() -> None:
    resume, jd = _resume_jd()
    good = Suggestion(
        type=SuggestionType.SUBSTITUTE_TOOL,
        resume_span_id=0,
        jd_span_id=0,
        original_text="SolidWorks",
        suggested_text="Autodesk Inventor",
        grounding="KB:equivalence:solidworks~inventor",
        rationale="x",
    )
    entail = FakeVerifier(EntailmentLabel.ENTAILMENT)
    result = validate_suggestions([good], resume, jd, verifier=entail)
    assert len(result.accepted) == 1


def test_contradicted_fact_rejected() -> None:
    resume, jd = _resume_jd()
    s = Suggestion(
        type=SuggestionType.ADD_KEYWORD,
        resume_span_id=0,
        jd_span_id=0,
        original_text="Designed fixtures in SolidWorks",
        suggested_text="Welding",
        grounding="implied_evidence",
        rationale="x",
    )
    contra = FakeVerifier(EntailmentLabel.CONTRADICTION)
    result = validate_suggestions([s], resume, jd, verifier=contra)
    assert not result.accepted
    assert "contradicted" in result.rejected[0][1]


def test_entailment_clears_conditional_flag() -> None:
    resume, jd = _resume_jd()
    s = Suggestion(
        type=SuggestionType.ADD_KEYWORD,
        resume_span_id=0,
        jd_span_id=0,
        original_text="Designed fixtures in SolidWorks",
        suggested_text="CAD",
        grounding="implied_evidence",
        rationale="x",
        conditional=True,
    )
    entail = FakeVerifier(EntailmentLabel.ENTAILMENT)
    result = validate_suggestions([s], resume, jd, verifier=entail)
    assert result.accepted[0].conditional is False


def test_neutral_keeps_conditional_flag() -> None:
    resume, jd = _resume_jd()
    s = Suggestion(
        type=SuggestionType.ADD_KEYWORD,
        resume_span_id=0,
        jd_span_id=0,
        original_text="Designed fixtures in SolidWorks",
        suggested_text="FEA",
        grounding="implied_evidence",
        rationale="x",
    )
    result = validate_suggestions([s], resume, jd, verifier=FakeVerifier(EntailmentLabel.NEUTRAL))
    assert result.accepted[0].conditional is True
