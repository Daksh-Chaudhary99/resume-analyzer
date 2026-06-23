"""Document ingestion: files → normalized text + span map."""

from resume_analyzer.ingestion.parser import ParsedDocument, parse_document

__all__ = ["ParsedDocument", "parse_document"]
