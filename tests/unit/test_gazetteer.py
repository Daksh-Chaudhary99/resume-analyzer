"""Tests for the deterministic spaCy gazetteer (no network required)."""

from __future__ import annotations

from resume_analyzer.extraction.gazetteer import get_skill_gazetteer


def test_finds_canonical_skills_with_offsets() -> None:
    gz = get_skill_gazetteer()
    text = "Built REST APIs with FastAPI and React; deployed on Docker."
    hits = {h.name for h in gz.find(text)}

    assert "FastAPI" in hits
    assert "React" in hits
    assert "Docker" in hits


def test_aliases_resolve_to_canonical() -> None:
    gz = get_skill_gazetteer()
    # "k8s" (KB alias) and "Golang" (skills.json alias) → canonical forms.
    hits = {h.name for h in gz.find("Experienced with k8s and Golang.")}

    assert "Kubernetes" in hits
    assert "Go" in hits


def test_offsets_point_at_matched_text() -> None:
    gz = get_skill_gazetteer()
    text = "Strong Python developer."
    hit = next(h for h in gz.find(text) if h.name == "Python")

    assert text[hit.start : hit.end] == hit.matched_text
    assert hit.matched_text.lower() == "python"


def test_longest_match_wins_over_nested() -> None:
    gz = get_skill_gazetteer()
    # "Spring Boot" should win over a nested "Spring" if both are vocab entries.
    hits = [h for h in gz.find("Backend with Spring Boot.") if h.start <= 13]
    names = {h.name for h in hits}

    assert "Spring Boot" in names


def test_no_false_positive_on_unrelated_text() -> None:
    gz = get_skill_gazetteer()
    hits = gz.find("Managed cross-functional stakeholder communications.")

    assert hits == []
