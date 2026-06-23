"""Per-JD-skill matching: exact → equivalent → semantic → missing.

For each JD skill we compute a single match strength ``m_i in [0,1]`` as the
*max* over three independent matchers, so a strong signal from any one wins:

    m_i = max( exact/lemma == 1.0,
               ontology-equivalence == confidence,
               min(cosine, semantic_cap) )

Order of preference (and the recorded :class:`MatchLevel`) follows evidence
strength, mirroring how ATS + human reviewers read resumes: a verbatim keyword
beats an interchangeable-tool inference, which beats mere semantic similarity.

The semantic term is *capped* (``settings.semantic_match_cap``) because high
cosine similarity does not guarantee an ATS keyword hit — it is a soft signal,
not a substitute for the literal token.
"""

from __future__ import annotations

import re

from resume_analyzer.config import get_settings
from resume_analyzer.knowledge.equivalence_kb import EquivalenceKB, get_equivalence_kb
from resume_analyzer.models.graphs import JDGraph, ResumeGraph
from resume_analyzer.models.report import MatchLevel, SkillMatch
from resume_analyzer.scoring.embeddings import EmbeddingProvider

_NON_ALNUM = re.compile(r"[^a-z0-9+#]+")


def normalize_skill(name: str, kb: EquivalenceKB) -> str:
    """Canonicalize a skill name for exact comparison.

    Lowercases, routes through the KB alias table (so "k8s" == "Kubernetes"),
    then strips non-alphanumerics (so "React.js" == "ReactJS" == "react js").
    Note: '+' and '#' are preserved so "C++"/"C#" remain distinct.
    """

    canonical = kb.canonicalize(name).lower()
    return _NON_ALNUM.sub(" ", canonical).strip()


def build_match_matrix(
    resume: ResumeGraph,
    jd: JDGraph,
    *,
    embedder: EmbeddingProvider | None = None,
    kb: EquivalenceKB | None = None,
) -> list[SkillMatch]:
    """Compute a :class:`SkillMatch` for every JD skill.

    ``embedder`` is optional: when ``None`` the semantic tier is skipped, which
    keeps the matcher fully deterministic (used by golden tests and any offline
    run). The exact + equivalence tiers are always deterministic.
    """

    settings = get_settings()
    kb = kb or get_equivalence_kb()

    resume_norms = {normalize_skill(s.name, kb): s.name for s in resume.skills}

    # Pre-embed once (batched) only if a semantic tier is requested.
    name_to_vec = {}
    if embedder is not None and resume.skills:
        texts = [s.name for s in resume.skills] + [s.name for s in jd.skills]
        name_to_vec = embedder.embed_many(texts)

    matches: list[SkillMatch] = []
    for jd_skill in jd.skills:
        jd_norm = normalize_skill(jd_skill.name, kb)

        # 1) Exact / lemmatized keyword match.
        if jd_norm in resume_norms:
            matches.append(
                SkillMatch(
                    jd_skill=jd_skill.name,
                    required=jd_skill.required,
                    weight=jd_skill.weight,
                    level=MatchLevel.EXACT,
                    score=1.0,
                    matched_resume_skill=resume_norms[jd_norm],
                    detail="Exact keyword match.",
                )
            )
            continue

        # 2) Ontology equivalence (interchangeable tool).
        best_equiv: tuple[str, float] | None = None
        for r_skill in resume.skills:
            ok, conf = kb.are_equivalent(jd_skill.name, r_skill.name)
            if ok and conf >= settings.equivalence_min_confidence and (
                best_equiv is None or conf > best_equiv[1]
            ):
                best_equiv = (r_skill.name, conf)
        if best_equiv is not None:
            matches.append(
                SkillMatch(
                    jd_skill=jd_skill.name,
                    required=jd_skill.required,
                    weight=jd_skill.weight,
                    level=MatchLevel.EQUIVALENT,
                    score=best_equiv[1],
                    matched_resume_skill=best_equiv[0],
                    detail=f"Interchangeable with '{best_equiv[0]}' (KB).",
                )
            )
            continue

        # 3) Semantic similarity (capped, optional).
        sem_score, sem_skill = _best_semantic(jd_skill.name, resume, name_to_vec, embedder)
        if embedder is not None and sem_score > 0.0:
            capped = min(sem_score, settings.semantic_match_cap)
            matches.append(
                SkillMatch(
                    jd_skill=jd_skill.name,
                    required=jd_skill.required,
                    weight=jd_skill.weight,
                    level=MatchLevel.SEMANTIC,
                    score=capped,
                    matched_resume_skill=sem_skill,
                    detail=f"Semantic similarity {sem_score:.2f} (capped {capped:.2f}).",
                )
            )
            continue

        # 4) No evidence.
        matches.append(
            SkillMatch(
                jd_skill=jd_skill.name,
                required=jd_skill.required,
                weight=jd_skill.weight,
                level=MatchLevel.MISSING,
                score=0.0,
                matched_resume_skill=None,
                detail="No matching evidence in resume.",
            )
        )

    return matches


def _best_semantic(
    jd_name: str,
    resume: ResumeGraph,
    name_to_vec: dict,
    embedder: EmbeddingProvider | None,
) -> tuple[float, str | None]:
    """Return the highest cosine match for ``jd_name`` against resume skills."""

    if embedder is None or jd_name not in name_to_vec:
        return 0.0, None
    jd_vec = name_to_vec[jd_name]
    best_score = 0.0
    best_skill: str | None = None
    for r_skill in resume.skills:
        vec = name_to_vec.get(r_skill.name)
        if vec is None:
            continue
        score = EmbeddingProvider.cosine(jd_vec, vec)
        if score > best_score:
            best_score, best_skill = score, r_skill.name
    return best_score, best_skill
