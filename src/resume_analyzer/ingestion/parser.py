"""Parse PDF/DOCX/plain-text resumes and JDs into normalized text.

Design notes
------------
* **Text-PDF vs scanned detection.** Digital PDFs carry an extractable text
  layer; scanned ones are images. We probe the text layer first and only fall
  back to OCR when it is effectively empty. This avoids paying OCR latency/cost
  on the common case. (OCR itself is deferred; we raise a clear error for now.)
* **Reading order.** Multi-column layouts break naive top-to-bottom stream
  order. PyMuPDF's ``"blocks"`` extraction returns layout blocks with bounding
  boxes; sorting by ``(column_bucket, y, x)`` reconstructs human reading order.
* **Normalization.** We collapse exotic whitespace and de-hyphenate line breaks
  so downstream character offsets are stable and meaningful.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document as DocxDocument

# A PDF whose entire extractable text layer is shorter than this is treated as
# scanned (image-only) and routed to the OCR fallback.
_MIN_TEXT_LAYER_CHARS = 40

_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# A hyphen at end of line followed by a lowercase continuation = soft wrap.
_DEHYPHENATE_RE = re.compile(r"(\w)-\n(\w)")


@dataclass(frozen=True)
class ParsedDocument:
    """The output of ingestion: clean text plus a little provenance."""

    text: str
    source_kind: str  # "pdf", "docx", or "text"
    char_count: int


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    """Parse raw bytes into a :class:`ParsedDocument`.

    Dispatch is by file extension; unknown extensions are treated as UTF-8 text.
    """

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(data)
    if suffix in {".docx", ".doc"}:
        return _parse_docx(data)
    return _parse_text(data)


def _normalize(text: str) -> str:
    """Collapse whitespace, repair soft hyphenation, trim trailing spaces."""

    text = _DEHYPHENATE_RE.sub(r"\1\2", text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    # Strip trailing spaces per line without destroying paragraph breaks.
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def _parse_pdf(data: bytes) -> ParsedDocument:
    """Extract reading-ordered text from a digital PDF.

    Raises:
        ValueError: if the PDF appears to be scanned (no usable text layer).
    """

    parts: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            # "blocks" → list of (x0, y0, x1, y1, text, block_no, block_type).
            blocks = [b for b in page.get_text("blocks") if b[4].strip()]
            page_width = page.rect.width or 1.0
            # Two-column heuristic: bucket by whether the block starts left or
            # right of the page midline, then read top-to-bottom within column.
            blocks.sort(key=lambda b: (0 if b[0] < page_width / 2 else 1, b[1], b[0]))
            parts.append("\n".join(b[4].strip() for b in blocks))

    raw = "\n\n".join(parts)
    if len(raw.strip()) < _MIN_TEXT_LAYER_CHARS:
        raise ValueError(
            "PDF has no usable text layer (likely scanned). OCR fallback is not "
            "yet enabled; please supply a digital PDF, DOCX, or text file."
        )
    text = _normalize(raw)
    return ParsedDocument(text=text, source_kind="pdf", char_count=len(text))


def _parse_docx(data: bytes) -> ParsedDocument:
    """Extract paragraph and table text from a DOCX file."""

    document = DocxDocument(io.BytesIO(data))
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append("  ".join(cells))
    text = _normalize("\n".join(lines))
    return ParsedDocument(text=text, source_kind="docx", char_count=len(text))


def _parse_text(data: bytes) -> ParsedDocument:
    """Decode plain-text bytes as UTF-8 (replacing undecodable bytes)."""

    text = _normalize(data.decode("utf-8", errors="replace"))
    return ParsedDocument(text=text, source_kind="text", char_count=len(text))
