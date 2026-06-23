"""Streamlit UI for the Resume ↔ JD analyzer.

Talks to the FastAPI service over HTTP so the UI stays a thin client and the
pipeline has a single entry point. Run the API first:

    uvicorn resume_analyzer.api.main:app --reload
    streamlit run streamlit_app/app.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("ANALYZER_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Resume ↔ JD Analyzer", page_icon="📄", layout="wide")
st.title("Resume ↔ JD Relevance Analyzer")
st.caption(
    "Deterministic relevance score + grounded, hallucination-checked suggestions."
)

left, right = st.columns(2)
with left:
    resume_file = st.file_uploader(
        "Resume (PDF, DOCX, or text)", type=["pdf", "docx", "txt"]
    )
with right:
    jd_text = st.text_area("Job description", height=260, placeholder="Paste the JD…")

if st.button("Analyze", type="primary", disabled=not (resume_file and jd_text)):
    with st.spinner("Analyzing…"):
        try:
            response = httpx.post(
                f"{API_URL}/analyze",
                files={"resume": (resume_file.name, resume_file.getvalue())},
                data={"jd_text": jd_text},
                timeout=120.0,
            )
            response.raise_for_status()
            report = response.json()
        except httpx.HTTPStatusError as exc:
            st.error(f"Analysis failed: {exc.response.text}")
            st.stop()
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
            st.stop()

    score = report["score"]
    col_a, col_b = st.columns(2)
    col_a.metric("Relevance score", f"{score['overall']:.1f} / 10")
    col_b.metric(
        "Projected (if applied)",
        f"{report['projected_score']:.1f} / 10",
        delta=round(report["projected_score"] - score["overall"], 1),
    )

    st.subheader("Skill match breakdown")
    st.dataframe(
        [
            {
                "JD skill": m["jd_skill"],
                "Required": "✓" if m["required"] else "",
                "Match": m["level"],
                "Strength": round(m["score"], 2),
                "Matched to": m["matched_resume_skill"] or "—",
                "Detail": m["detail"],
            }
            for m in score["matches"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Suggestions")
    if not report["suggestions"]:
        st.info("No grounded suggestions — the resume already aligns well.")
    for s in report["suggestions"]:
        tag = " · needs your confirmation" if s["conditional"] else ""
        with st.container(border=True):
            st.markdown(f"**{s['type'].replace('_', ' ').title()}**{tag}")
            st.markdown(f"`{s['original_text']}` → `{s['suggested_text']}`")
            st.caption(f"{s['rationale']}  \nGrounding: `{s['grounding']}`")

    if report["warnings"]:
        with st.expander("Warnings"):
            for w in report["warnings"]:
                st.write("•", w)
