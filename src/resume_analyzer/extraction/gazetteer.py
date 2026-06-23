"""Deterministic skill recognition via a spaCy ``PhraseMatcher`` gazetteer.

Why a gazetteer alongside the LLM extractor
-------------------------------------------
LLM extraction is great at *implicit/contextual* skills but can miss or rename
verbatim mentions. A gazetteer is the complementary half: pure dictionary
matching over the full document gives **high-precision, zero-hallucination**
recall of known skills with exact character offsets. The pipeline unions the
two (LLM ∪ gazetteer), so a skill listed plainly is never dropped just because
the model overlooked it.

Implementation notes
--------------------
* We use ``spacy.blank("en")`` — a tokenizer with no statistical model — so the
  gazetteer needs **no model download** and is fully deterministic. ``PhraseMatcher``
  only requires a tokenizer + vocab.
* Matching is case-insensitive (``attr="LOWER"``). Both the patterns and the
  document pass through the same tokenizer, so punctuated tokens like ``C++`` and
  ``Vue.js`` tokenize identically on each side and match correctly.
* Overlapping matches are resolved greedily by longest span first, so
  ``React Native`` wins over a nested ``React``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import spacy
from spacy.matcher import PhraseMatcher

from resume_analyzer.knowledge.equivalence_kb import get_equivalence_kb


@dataclass(frozen=True)
class GazetteerHit:
    """A verbatim skill mention located in source text."""

    name: str  # canonical skill name to emit
    category: str
    matched_text: str  # the exact substring matched
    start: int  # char offset (inclusive)
    end: int  # char offset (exclusive)


class SkillGazetteer:
    """Case-insensitive phrase matcher over a curated skill vocabulary."""

    def __init__(self, vocabulary: dict[str, tuple[str, str]]) -> None:
        # vocabulary: surface_phrase (any case) -> (canonical_name, category)
        self._nlp = spacy.blank("en")
        self._matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        # canonical.lower() -> (canonical, category), resolved on match.
        self._meta: dict[str, tuple[str, str]] = {}
        patterns_by_label: dict[str, list] = {}
        for phrase, (canonical, category) in vocabulary.items():
            if not phrase.strip():
                continue
            self._meta[canonical.lower()] = (canonical, category)
            patterns_by_label.setdefault(canonical, []).append(
                self._nlp.make_doc(phrase)
            )
        for label, patterns in patterns_by_label.items():
            self._matcher.add(label, patterns)

    def find(self, text: str) -> list[GazetteerHit]:
        """Return non-overlapping skill hits in ``text``, ordered by position."""

        doc = self._nlp.make_doc(text)
        raw: list[tuple[int, int, str, str]] = []
        for match_id, start, end in self._matcher(doc):
            label = self._nlp.vocab.strings[match_id]
            span = doc[start:end]
            raw.append((span.start_char, span.end_char, label, span.text))

        # Greedy longest-match-first, then earliest, to drop nested overlaps.
        raw.sort(key=lambda r: (-(r[1] - r[0]), r[0]))
        chosen: list[GazetteerHit] = []
        occupied: list[tuple[int, int]] = []
        for s, e, label, txt in raw:
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            canonical, category = self._meta[label.lower()]
            chosen.append(
                GazetteerHit(
                    name=canonical, category=category, matched_text=txt, start=s, end=e
                )
            )
        chosen.sort(key=lambda h: h.start)
        return chosen


def _build_vocabulary() -> dict[str, tuple[str, str]]:
    """Assemble the matcher vocabulary from the skills file + equivalence KB."""

    vocab: dict[str, tuple[str, str]] = {}

    resource = resources.files("resume_analyzer.extraction.data").joinpath(
        "skills.json"
    )
    payload = json.loads(resource.read_text(encoding="utf-8"))
    for entry in payload.get("skills", []):
        canonical: str = entry["canonical"]
        category: str = entry.get("category", "")
        vocab[canonical.lower()] = (canonical, category)
        for alias in entry.get("aliases", []):
            vocab[alias.lower()] = (canonical, category)

    # Merge in every KB-known tool + its aliases so equivalence targets (e.g.
    # SolidWorks, Inventor) are always recognized without duplicating them here.
    kb = get_equivalence_kb()
    for tool, category in kb.tools_with_categories():
        vocab.setdefault(tool.lower(), (tool, category))
    for alias, canonical in kb.alias_items():
        vocab.setdefault(alias.lower(), (canonical, kb.category_of(canonical)))

    return vocab


@lru_cache(maxsize=1)
def get_skill_gazetteer() -> SkillGazetteer:
    """Return a cached :class:`SkillGazetteer` built from bundled vocab + KB."""

    return SkillGazetteer(_build_vocabulary())
