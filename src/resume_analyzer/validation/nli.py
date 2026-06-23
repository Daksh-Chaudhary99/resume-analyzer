"""Natural Language Inference (entailment) verifier.

The verifier answers: *does the resume span (premise) entail the claim implied
by a suggestion (hypothesis)?* It is the guardrail that stops the pipeline from
asserting experience the candidate never stated — a reworded bullet or an added
keyword must be **entailed** by existing text, not merely plausible.

Independence matters: we run this on a *different* model than the generator
(``settings.nebius_verifier_model``) so the verifier does not share and excuse
the generator's failure modes. The ``EntailmentVerifier`` protocol keeps the
implementation swappable — a local DeBERTa-MNLI cross-encoder can replace the
LLM verifier later without touching the gate.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel, Field

from resume_analyzer.llm.client import LLMClient, get_llm_client


class EntailmentLabel(StrEnum):
    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class EntailmentVerdict(BaseModel):
    """Structured verifier output."""

    label: EntailmentLabel
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class EntailmentVerifier(Protocol):
    """Anything that can score premise→hypothesis entailment."""

    def verify(self, premise: str, hypothesis: str) -> EntailmentVerdict: ...


_NLI_SYSTEM = """\
You are a strict Natural Language Inference classifier.

Given a PREMISE (text from a resume) and a HYPOTHESIS (a claim), decide:
- entailment: the premise clearly supports the hypothesis as true.
- neutral: the premise neither supports nor contradicts it.
- contradiction: the premise contradicts the hypothesis.

Judge ONLY from the premise. Do not use outside knowledge or assumptions.
Be conservative: prefer neutral over entailment when support is not explicit.
"""


class NebiusEntailmentVerifier:
    """LLM-as-verifier using the configured Nebius verifier model."""

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or get_llm_client()

    def verify(self, premise: str, hypothesis: str) -> EntailmentVerdict:
        return self._client.extract(
            response_model=EntailmentVerdict,
            system=_NLI_SYSTEM,
            user=f"PREMISE:\n{premise}\n\nHYPOTHESIS:\n{hypothesis}",
            use_verifier_model=True,
        )


@lru_cache(maxsize=1)
def get_entailment_verifier() -> EntailmentVerifier:
    """Return a cached default entailment verifier."""

    return NebiusEntailmentVerifier()
