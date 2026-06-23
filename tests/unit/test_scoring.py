"""Golden + determinism tests for the deterministic scorer.

The score must be a pure function of its inputs: same resume + JD → identical
``X.X / 10`` every run. These tests pin exact values, so any accidental
non-determinism or formula drift fails loudly.
"""

from __future__ import annotations

from conftest import make_jd, make_resume
from resume_analyzer.models.report import MatchLevel
from resume_analyzer.scoring.scorer import score_resume


def test_perfect_match_scores_ten() -> None:
    resume = make_resume([("Python", "Python"), ("React", "React")])
    jd = make_jd([("Python", True, 1.0), ("React", True, 1.0)])

    breakdown = score_resume(resume, jd, embedder=None)

    assert breakdown.overall == 10.0
    assert breakdown.required_coverage == 1.0
    assert all(m.level == MatchLevel.EXACT for m in breakdown.matches)


def test_equivalent_tool_partial_credit() -> None:
    # Resume has SolidWorks; JD wants Inventor → KB equivalence (conf 0.85).
    resume = make_resume([("SolidWorks", "SolidWorks")])
    jd = make_jd([("Autodesk Inventor", True, 1.0)])

    breakdown = score_resume(resume, jd, embedder=None)

    assert breakdown.matches[0].level == MatchLevel.EQUIVALENT
    assert breakdown.overall == 8.5  # 10 * 0.85


def test_missing_skill_scores_zero_contribution() -> None:
    resume = make_resume([("Python", "Python")])
    jd = make_jd([("Python", True, 1.0), ("Kubernetes", True, 1.0)])

    breakdown = score_resume(resume, jd, embedder=None)

    # One exact (1.0), one missing (0.0), equal weights → 5.0.
    assert breakdown.overall == 5.0


def test_preferred_skills_are_down_weighted() -> None:
    resume = make_resume([("Python", "Python")])
    # Required Python matched; preferred Go missing. Preferred λ=0.4.
    jd = make_jd([("Python", True, 1.0), ("Go", False, 1.0)])

    breakdown = score_resume(resume, jd, embedder=None)

    # num = 1.0 ; den = 1.0 + 0.4*1.0 = 1.4 → 7.142857 → rounded 7.1
    assert breakdown.overall == 7.1


def test_scoring_is_deterministic() -> None:
    resume = make_resume([("Python", "Python"), ("AWS", "AWS")])
    jd = make_jd([("Python", True, 1.0), ("Azure", False, 0.5)])

    first = score_resume(resume, jd, embedder=None)
    second = score_resume(resume, jd, embedder=None)

    assert first.model_dump() == second.model_dump()
