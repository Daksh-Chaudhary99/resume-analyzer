# Resume ↔ JD Relevance Analyzer

Score a resume against a job description and generate **grounded, hallucination-checked**
suggestions to personalize the resume and improve ATS relevance.

## Design principles

- **The score is deterministic, not LLM-generated.** An LLM never emits the scalar score.
  The relevance score is computed by a reproducible matching engine that mirrors how ATS
  systems read resumes (exact/lemmatized keyword match + curated tool-equivalence +
  capped semantic similarity).
- **The LLM only does structured extraction and constrained suggestion generation.**
- **Every suggestion is grounded.** Each suggestion must cite a resume span, a JD span, and a
  grounding source, and must pass a validation gate (schema → provenance → NLI entailment)
  before it reaches the user. Suggestions can re-label existing evidence but never assert
  experience the candidate does not have.

## Pipeline

```
parse → extract to typed graphs → deterministic match/score → gap diff
      → constrained suggestion gen → validation gate → report
```

## Stack

- Python 3.11+
- Self-hosted OpenAI-compatible models on Modal (vLLM) for chat, verifier, and embeddings
- FastAPI (REST) + Streamlit (UI)
- Pydantic v2 contracts; `instructor` for schema-validated LLM outputs
- spaCy gazetteer for high-precision skill NER

## Setup

```powershell
# Install uv: https://docs.astral.sh/uv/
uv venv
uv pip install -e ".[dev]"
python -m spacy download en_core_web_sm

Copy-Item .env.example .env   # then fill in your Modal endpoints + proxy-auth token
```

## Model backends (Modal)

The pipeline talks to three OpenAI-compatible vLLM servers, one per role
(chat / verifier / embeddings), deployed on Modal:

```powershell
modal deploy modal_app/llm_service.py
```

Modal prints one URL per endpoint. Append `/v1` to each and set `CHAT_BASE_URL`,
`VERIFIER_BASE_URL`, and `EMBEDDING_BASE_URL` in `.env`, along with the
`MODAL_KEY` / `MODAL_SECRET` proxy-auth token. Endpoints scale to zero when idle
(cheap, but the first call after idle pays a cold start). See
`modal_app/llm_service.py` to change models or GPU.

## Run

```powershell
# API
uvicorn resume_analyzer.api.main:app --reload

# UI (separate terminal)
streamlit run streamlit_app/app.py
```

## Test

```powershell
pytest
```

## Project layout

```
src/resume_analyzer/
  config.py            # settings (endpoint URLs, proxy-auth, tuning knobs)
  models/              # Pydantic contracts: graphs, suggestions, report
  ingestion/           # PDF/DOCX/text → normalized text + span map
  llm/                 # OpenAI-compatible client wrapper + prompts
  extraction/          # LLM structured extraction + gazetteer NER
  knowledge/           # tool-equivalence knowledge base
  scoring/             # deterministic matcher + scorer + embeddings
  suggestions/         # gap analysis + constrained generator
  validation/          # provenance + NLI entailment gate
  pipeline/            # orchestrator state machine
  api/                 # FastAPI app
streamlit_app/         # Streamlit UI
tests/                 # unit + integration + golden fixtures
```
