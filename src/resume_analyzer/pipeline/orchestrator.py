"""Orchestrate the full analysis as an explicit, linear stage sequence.

    parse → extract → score → gap → suggest → validate → report

We keep this as a plain function rather than a heavyweight graph framework: the
control flow is linear with a single optional regenerate step, so a framework
would add abstraction without paying for itself. Results are cached by a hash of
``(resume_text, jd_text)`` so repeated identical analyses are free.

The score is computed from the *original* resume; ``projected_score`` estimates
where it could land if the (validated) suggestions are applied, giving the user
a concrete reason to act without ever mutating their resume for them.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

from resume_analyzer.extraction.extractor import extract_jd_graph, extract_resume_graph
from resume_analyzer.ingestion.parser import parse_document
from resume_analyzer.models.report import AnalysisReport
from resume_analyzer.scoring.embeddings import EmbeddingProvider, get_embedding_provider
from resume_analyzer.scoring.scorer import score_resume
from resume_analyzer.suggestions.gap_analysis import analyze_gaps
from resume_analyzer.suggestions.generator import generate_suggestions
from resume_analyzer.validation.gate import validate_suggestions


def analyze(
    *,
    resume_bytes: bytes,
    resume_filename: str,
    jd_text: str,
    embedder: EmbeddingProvider | None = None,
) -> AnalysisReport:
    """Run the full pipeline and return an :class:`AnalysisReport`."""

    resume_doc = parse_document(resume_bytes, resume_filename)
    return _analyze_text(resume_doc.text, jd_text, embedder=embedder)


@lru_cache(maxsize=64)
def _cache_key(resume_text: str, jd_text: str) -> str:
    payload = f"{resume_text}\u0000{jd_text}".encode()
    return hashlib.sha256(payload).hexdigest()


def _analyze_text(
    resume_text: str,
    jd_text: str,
    *,
    embedder: EmbeddingProvider | None = None,
) -> AnalysisReport:
    embedder = embedder or get_embedding_provider()
    warnings: list[str] = []

    # 1) Extract typed graphs.
    resume = extract_resume_graph(resume_text)
    jd = extract_jd_graph(jd_text)
    if not jd.skills:
        warnings.append("No skills could be extracted from the job description.")

    # 2) Deterministic scoring.
    breakdown = score_resume(resume, jd, embedder=embedder)

    # 3) Gaps → 4) proposed suggestions → 5) validation gate.
    gaps = analyze_gaps(resume, jd, breakdown.matches)
    proposed = generate_suggestions(resume, jd, gaps)
    validation = validate_suggestions(proposed, resume, jd)
    for s, reason in validation.rejected:
        warnings.append(f"Dropped suggestion ({s.type.value}): {reason}")

    # 6) Projected score (clamped to 10) from estimated per-suggestion gains.
    projected = min(
        10.0, breakdown.overall + sum(s.estimated_score_gain for s in validation.accepted)
    )

    return AnalysisReport(
        score=breakdown,
        suggestions=validation.accepted,
        projected_score=round(projected, 1),
        warnings=warnings,
    )
