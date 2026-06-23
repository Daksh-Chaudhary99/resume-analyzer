"""FastAPI app: upload a resume + JD, get a grounded analysis report.

Validation and error handling live at this boundary (untrusted input enters
here): file size limits, content-type tolerance, and conversion of pipeline
``ValueError``s (e.g. scanned PDF) into clean 4xx responses rather than 500s.
"""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from resume_analyzer.models.report import AnalysisReport
from resume_analyzer.pipeline.orchestrator import analyze

# 5 MB upper bound on uploads — resumes are small; this caps abuse / memory use.
_MAX_RESUME_BYTES = 5 * 1024 * 1024

app = FastAPI(
    title="Resume ↔ JD Relevance Analyzer",
    version="0.1.0",
    summary="Deterministic relevance scoring + grounded personalization suggestions.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""

    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisReport)
async def analyze_endpoint(
    resume: UploadFile = File(..., description="Resume file (PDF, DOCX, or text)."),
    jd_text: str = Form(..., description="Job description text."),
) -> AnalysisReport:
    """Analyze a resume against a job description."""

    if not jd_text.strip():
        raise HTTPException(status_code=422, detail="jd_text must not be empty.")

    data = await resume.read()
    if not data:
        raise HTTPException(status_code=422, detail="Resume file is empty.")
    if len(data) > _MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail="Resume file too large (max 5 MB).")

    try:
        return analyze(
            resume_bytes=data,
            resume_filename=resume.filename or "resume.txt",
            jd_text=jd_text,
        )
    except ValueError as exc:
        # Expected, user-correctable problems (e.g. scanned PDF, no text layer).
        raise HTTPException(status_code=422, detail=str(exc)) from exc
