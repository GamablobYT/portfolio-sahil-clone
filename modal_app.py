"""
Modal Serverless GPU LLM Service for sahil.gg — vLLM (FP8 + Dynamic LoRA on L4).

Architecture split:
  - Vercel serves sahil.gg frontend + lightweight FastAPI backend (Guestbook,
    Neon Postgres, Date Pass bridge, Ping webhooks, Media API, Photos).
  - Modal runs vLLM serving `google/gemma-4-12B-it` in native L4 FP8 with
    Sahil's r=16 LoRA adapter loaded dynamically (`--enable-lora`):
      * `model="google/gemma-4-12B-it"` -> Stage 1 Base Router (LoRA OFF)
      * `model="sahil"`                 -> Stage 2 Sahil Voice LoRA (LoRA ON)
    Both share one L4 GPU with continuous batching & prefix caching!

Deploy:
  1. Upload your private trained LoRA adapter to a Modal Volume:
       modal volume create sahil-clone-vol
       modal volume put sahil-clone-vol ./outputs/gemma4_12b_sahil_v2_lora /adapters/gemma4_12b_sahil_v2_lora
  2. Create a Modal Secret named `sahil-llm-secrets` containing:
       LLM_ENDPOINT_SECRET=<random-long-secret>
       HF_TOKEN=<optional-hf-token>
  3. Deploy:
       modal deploy modal_app.py
  4. Copy the printed Modal URL into Vercel as `LLM_ENDPOINT_URL`
     (along with the exact same `LLM_ENDPOINT_SECRET`).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "sahil-gg-vllm"
VOLUME_NAME = "sahil-clone-vol"
SECRET_NAME = "sahil-llm-secrets"

MODEL_ID = "google/gemma-4-12B-it"
LORA_NAME = "sahil"
ADAPTER_VOL_PATH = "/vol/adapters/gemma4_12b_sahil_v2_lora"
HF_CACHE_VOL_PATH = "/vol/hf_cache"
VLLM_CACHE_VOL_PATH = "/vol/vllm_cache"
VLLM_PORT = 8000

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.19.1",
        "huggingface_hub[hf_transfer]>=0.30.0",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_VOL_PATH,
            "VLLM_CACHE_ROOT": VLLM_CACHE_VOL_PATH,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
)

app = modal.App(APP_NAME, image=vllm_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu="L4",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    scaledown_window=180,
    timeout=600,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=600)
def serve_vllm() -> None:
    os.makedirs(HF_CACHE_VOL_PATH, exist_ok=True)
    os.makedirs(VLLM_CACHE_VOL_PATH, exist_ok=True)

    adapter_dir = Path(os.environ.get("ADAPTER_PATH", ADAPTER_VOL_PATH))
    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"LoRA adapter directory missing at {adapter_dir}. "
            "Upload it first via: modal volume put sahil-clone-vol "
            "./outputs/gemma4_12b_sahil_v2_lora /adapters/gemma4_12b_sahil_v2_lora"
        )

    model_id = os.environ.get("MODEL_ID", MODEL_ID)
    lora_name = os.environ.get("LLM_LORA_NAME", LORA_NAME)
    api_key = os.environ.get("LLM_ENDPOINT_SECRET", "").strip()

    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--quantization",
        "fp8",
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0,"audio":0}',
        "--enable-lora",
        "--max-lora-rank",
        "16",
        "--lora-modules",
        f"{lora_name}={adapter_dir}",
        "--served-model-name",
        model_id,
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])

    print("[modal-vllm] Launching:", " ".join(cmd[:16]), "...")
    subprocess.Popen(cmd)
