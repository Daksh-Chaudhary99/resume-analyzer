"""Tests for ingestion normalization and the deterministic suggestion path."""

from __future__ import annotations

from conftest import make_jd, make_resume
from resume_analyzer.ingestion.parser import parse_document
from resume_analyzer.models.report import MatchLevel
from resume_analyzer.scoring.matcher import build_match_matrix
from resume_analyzer.suggestions.gap_analysis import GapKind, analyze_gaps
from resume_analyzer.suggestions.generator import _substitute_tool


def test_text_normalization_dehyphenates_and_collapses() -> None:
    raw = b"Soft-\nware   engineer\t\twith   AWS"
    doc = parse_document(raw, "resume.txt")
    assert "Software engineer with AWS" in doc.text
    assert doc.source_kind == "text"


def test_equivalent_gap_yields_deterministic_substitution() -> None:
    resume = make_resume([("SolidWorks", "SolidWorks")])
    jd = make_jd([("Autodesk Inventor", True, 1.0)])

    matches = build_match_matrix(resume, jd, embedder=None)
    assert matches[0].level == MatchLevel.EQUIVALENT

    gaps = analyze_gaps(resume, jd, matches)
    assert gaps[0].kind == GapKind.MISMATCHED_EQUIVALENT

    suggestion = _substitute_tool(gaps[0])
    assert suggestion is not None
    assert suggestion.original_text == "SolidWorks"
    assert suggestion.suggested_text == "Autodesk Inventor"
    assert suggestion.conditional is False
    assert "solidworks~autodesk inventor" in suggestion.grounding
