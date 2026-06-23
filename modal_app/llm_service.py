"""Modal deployment: three OpenAI-compatible vLLM servers.

This file deploys the model backends the pipeline talks to. Each *role* is an
independent Modal web endpoint running vLLM's OpenAI-compatible server, so the
client can point at three URLs:

    chat      → generator (extraction, suggestions)
    verifier  → a DIFFERENT model for the NLI entailment gate (independence)
    embed     → embedding model for the capped semantic match tier

Deploy
------
    modal deploy modal_app/llm_service.py

Modal prints a URL per web endpoint, e.g.
    https://<workspace>--resume-analyzer-llm-serve-chat.modal.run
Append ``/v1`` and put them in ``.env`` as ``CHAT_BASE_URL`` etc. The endpoints
are protected with **proxy auth**; create a token in the Modal dashboard and set
``MODAL_KEY`` / ``MODAL_SECRET`` in ``.env`` (sent as headers by the client).

Cost / latency notes
--------------------
* ``scaledown_window`` lets idle containers stop (scale-to-zero) to save credits.
  The tradeoff is **cold starts**: the first request after idle pays model load
  (tens of seconds to minutes). For a snappier demo set ``min_containers=1`` on
  the chat server — but that bills continuously.
* Weights are cached on a Modal Volume (``HF_HOME``), so only the *first ever*
  pull is slow; later cold starts reload from the volume, not the internet.
* Defaults are small open models on a single L4 (24 GB) to keep credit burn low.
  Scale up the model + GPU (e.g. ``gpu="A100"``) by editing the constants below.
"""

from __future__ import annotations

import subprocess

import modal

# --- Model + hardware configuration (edit to scale up) ---
CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
VERIFIER_MODEL = "microsoft/Phi-3.5-mini-instruct"  # different family → independence
EMBED_MODEL = "BAAI/bge-base-en-v1.5"

GPU = "L4"
VLLM_PORT = 8000
MAX_MODEL_LEN = 8192
# Stop idle containers after 5 min of no requests (scale-to-zero).
SCALEDOWN_WINDOW = 5 * 60
# Allow up to 30 min for the first cold start (model download + load).
STARTUP_TIMEOUT = 30 * 60

# vLLM image with fast HF downloads enabled.
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.6.6", "huggingface_hub[hf_transfer]==0.26.2")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/huggingface"})
)

# Persist downloaded weights across cold starts.
hf_cache = modal.Volume.from_name("resume-analyzer-hf-cache", create_if_missing=True)

app = modal.App("resume-analyzer-llm")


def _serve_vllm(model: str, *, embed: bool = False) -> None:
    """Launch vLLM's OpenAI-compatible server for ``model`` on ``VLLM_PORT``.

    ``modal.web_server`` only needs the port to start listening; vLLM serves
    ``/v1/chat/completions`` (and ``/v1/embeddings`` in embed mode), which is
    exactly the surface the ``openai`` SDK + ``instructor`` expect.
    """

    cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--served-model-name",
        model,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.92",
    ]
    if embed:
        cmd += ["--task", "embed"]
    subprocess.Popen(cmd)


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/cache/huggingface": hf_cache},
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=STARTUP_TIMEOUT,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=STARTUP_TIMEOUT, requires_proxy_auth=True)
def serve_chat() -> None:
    """Generator endpoint (extraction + suggestions)."""

    _serve_vllm(CHAT_MODEL)


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/cache/huggingface": hf_cache},
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=STARTUP_TIMEOUT,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=STARTUP_TIMEOUT, requires_proxy_auth=True)
def serve_verifier() -> None:
    """NLI entailment verifier endpoint (a different model from the generator)."""

    _serve_vllm(VERIFIER_MODEL)


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/cache/huggingface": hf_cache},
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=STARTUP_TIMEOUT,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=VLLM_PORT, startup_timeout=STARTUP_TIMEOUT, requires_proxy_auth=True)
def serve_embed() -> None:
    """Embedding endpoint for the semantic match tier."""

    _serve_vllm(EMBED_MODEL, embed=True)
