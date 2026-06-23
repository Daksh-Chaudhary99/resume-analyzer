"""Validation gate: provenance + entailment checks for suggestions."""

from resume_analyzer.validation.gate import ValidationResult, validate_suggestions
from resume_analyzer.validation.nli import (
    EntailmentLabel,
    EntailmentVerifier,
    NebiusEntailmentVerifier,
    get_entailment_verifier,
)

__all__ = [
    "ValidationResult",
    "validate_suggestions",
    "EntailmentLabel",
    "EntailmentVerifier",
    "NebiusEntailmentVerifier",
    "get_entailment_verifier",
]
