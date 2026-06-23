"""Gap analysis and constrained suggestion generation."""

from resume_analyzer.suggestions.gap_analysis import Gap, GapKind, analyze_gaps
from resume_analyzer.suggestions.generator import generate_suggestions

__all__ = ["Gap", "GapKind", "analyze_gaps", "generate_suggestions"]
