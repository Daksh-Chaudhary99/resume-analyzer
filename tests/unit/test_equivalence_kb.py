"""Tests for the curated tool-equivalence knowledge base."""

from __future__ import annotations

from resume_analyzer.knowledge.equivalence_kb import get_equivalence_kb


def test_interchangeable_cad_tools() -> None:
    kb = get_equivalence_kb()
    ok, conf = kb.are_equivalent("SolidWorks", "Autodesk Inventor")
    assert ok
    assert conf == 0.85


def test_unrelated_tools_not_equivalent() -> None:
    kb = get_equivalence_kb()
    ok, conf = kb.are_equivalent("Photoshop", "AutoCAD")
    assert not ok
    assert conf == 0.0


def test_alias_resolution() -> None:
    kb = get_equivalence_kb()
    assert kb.canonicalize("k8s") == "Kubernetes"
    assert kb.canonicalize("react.js") == "React"
    # Alias makes these resolve as identical.
    ok, conf = kb.are_equivalent("postgres", "PostgreSQL")
    assert ok
    assert conf == 1.0


def test_equivalents_excludes_self() -> None:
    kb = get_equivalence_kb()
    names = {e.canonical for e in kb.equivalents_of("SolidWorks")}
    assert "SolidWorks" not in names
    assert "Autodesk Inventor" in names
