"""Curated tool-equivalence knowledge base.

This KB is the project's anti-hallucination *moat* for tool substitution. The
LLM may *propose* a substitution (e.g. SolidWorks → Inventor), but the
substitution is only honored if it exists here above a confidence threshold.
That keeps equivalence judgments auditable and out of the model's discretion,
preventing nonsense like "Photoshop ≈ AutoCAD".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class Equivalence:
    """A candidate substitution target."""

    canonical: str
    category: str
    confidence: float


class EquivalenceKB:
    """In-memory index over the curated equivalence groups.

    Lookups are normalization-insensitive: names are lowercased and routed
    through the alias table before resolution, so "k8s", "Kubernetes", and
    "kubernetes" all resolve identically.
    """

    def __init__(self, payload: dict) -> None:
        self._aliases: dict[str, str] = {
            k.lower(): v for k, v in payload.get("aliases", {}).items()
        }
        # Map a canonical (lowercased) tool name -> (category, confidence, members).
        self._group_of: dict[str, tuple[str, float, list[str]]] = {}
        for group in payload.get("groups", []):
            members: list[str] = group["tools"]
            category: str = group["category"]
            confidence: float = float(group["confidence"])
            for tool in members:
                self._group_of[tool.lower()] = (category, confidence, members)

    def canonicalize(self, name: str) -> str:
        """Resolve aliases to a canonical tool name (identity if unknown)."""

        key = name.strip().lower()
        return self._aliases.get(key, name.strip())

    def are_equivalent(self, a: str, b: str) -> tuple[bool, float]:
        """Return ``(is_equivalent, confidence)`` for two tool names.

        Identical names short-circuit to ``(True, 1.0)``. Otherwise both are
        canonicalized and checked for shared group membership.
        """

        ca, cb = self.canonicalize(a), self.canonicalize(b)
        if ca.lower() == cb.lower():
            return True, 1.0
        ga = self._group_of.get(ca.lower())
        gb = self._group_of.get(cb.lower())
        if ga and gb and ga[2] is gb[2]:
            return True, ga[1]
        return False, 0.0

    def equivalents_of(self, name: str) -> list[Equivalence]:
        """List interchangeable tools for ``name`` (excluding itself)."""

        canonical = self.canonicalize(name)
        group = self._group_of.get(canonical.lower())
        if not group:
            return []
        category, confidence, members = group
        return [
            Equivalence(canonical=m, category=category, confidence=confidence)
            for m in members
            if m.lower() != canonical.lower()
        ]

    def all_known_tools(self) -> list[str]:
        """Return every canonical tool name known to the KB (for the gazetteer)."""

        return sorted({members[0] for _, (_, _, members) in self._group_of.items()} |
                      {t for t in self._group_of})

    def tools_with_categories(self) -> list[tuple[str, str]]:
        """Yield ``(tool_name, category)`` for every tool in every group.

        Used to seed the gazetteer's vocabulary so KB-known tools are always
        recognized, independent of the static skills list.
        """

        out: dict[str, str] = {}
        for _key, (category, _conf, members) in self._group_of.items():
            for member in members:
                out[member] = category
        return list(out.items())

    def alias_items(self) -> list[tuple[str, str]]:
        """Return ``(alias, canonical)`` pairs from the alias table."""

        return list(self._aliases.items())

    def category_of(self, name: str) -> str:
        """Return the category for a (canonicalized) tool, or empty string."""

        group = self._group_of.get(self.canonicalize(name).lower())
        return group[0] if group else ""



@lru_cache(maxsize=1)
def get_equivalence_kb() -> EquivalenceKB:
    """Load and cache the bundled equivalence KB from package data."""

    resource = resources.files("resume_analyzer.knowledge.data").joinpath(
        "equivalences.json"
    )
    payload = json.loads(resource.read_text(encoding="utf-8"))
    return EquivalenceKB(payload)
