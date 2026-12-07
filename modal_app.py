"""
Modal Serverless GPU LLM Service for sahil.gg — vLLM (FP8 + Dynamic LoRA on L4)
with Modal GPU Memory Snapshots for fast cold starts.

Architecture split:
  - Vercel serves sahil.gg frontend + lightweight FastAPI backend (Guestbook,
    Neon Postgres, Date Pass bridge, Ping webhooks, Media API, Photos).
  - Modal runs vLLM serving `google/gemma-4-12B-it` in native L4 FP8 with
    Sahil's r=16 LoRA adapter loaded dynamically (`--enable-lora`):
      * `model="google/gemma-4-12B-it"` -> Stage 1 Base Router (LoRA OFF)
      * `model="sahil"`                 -> Stage 2 Sahil Voice LoRA (LoRA ON)
    Both share one L4 GPU with continuous batching & prefix caching!

Cold-start optimization:
  - Uses Modal CPU + GPU Memory Snapshots (`enable_memory_snapshot=True` +
    `experimental_options={"enable_gpu_snapshot": True}`):
      * `@modal.enter(snap=True)` boots vLLM, loads the FP8 base model + LoRA,
        and fires 1-token warmup requests for both base & LoRA so Triton
        kernels are compiled and baked into the snapshot.
      * Subsequent cold starts restore VRAM + RAM directly from the snapshot
        in ~20-40s instead of ~2m15s!
  - `label="sahil-gg-vllm-serve-vllm"` preserves the existing endpoint URL:
      https://<workspace>--sahil-gg-vllm-serve-vllm.modal.run

Deploy:
  1. Upload your private trained LoRA adapter to a Modal Volume:
       modal volume create sahil-clone-vol
       modal volume put sahil-clone-vol ./outputs/gemma4_12b_sahil_v2_lora /adapters/gemma4_12b_sahil_v2_lora
  2. Create a Modal Secret named `sahil-llm-secrets` containing:
       LLM_ENDPOINT_SECRET=<random-long-secret>
       HF_TOKEN=<optional-hf-token>
  3. Deploy:
       modal deploy project_hmm/modal_app.py
  4. Hit the endpoint once after deploy to build & cache the GPU memory
     snapshot (that single first boot takes ~2 min; all later cold starts
     restore from the snapshot).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

APP_NAME = "sahil-gg-vllm"
ENDPOINT_LABEL = "sahil-gg-vllm-serve-vllm"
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
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        }
    )
)

app = modal.App(APP_NAME, image=vllm_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    api_key: str = "",
    timeout: float = 10.0,
) -> tuple[int, str]:
    headers = {"Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


@app.cls(
    gpu="L4",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    scaledown_window=180,
    timeout=600,
)
@modal.concurrent(max_inputs=32)
class VllmServer:
    proc: subprocess.Popen | None = None
    api_key: str = ""
    model_id: str = MODEL_ID
    lora_name: str = LORA_NAME

    def _wait_for_health(self, *, timeout_s: float = 540.0) -> None:
        deadline = time.monotonic() + timeout_s
        url = f"http://127.0.0.1:{VLLM_PORT}/health"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM process exited unexpectedly during startup (code={self.proc.returncode})"
                )
            try:
                status, _ = _http_request(url, api_key=self.api_key, timeout=3.0)
                if status == 200:
                    return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1.0)
        raise TimeoutError(f"vLLM did not pass /health within {timeout_s:.0f}s")

    def _warmup_model(self, target_model: str) -> None:
        url = f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions"
        payload = {
            "model": target_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0.0,
        }
        status, body = _http_request(
            url,
            method="POST",
            payload=payload,
            api_key=self.api_key,
            timeout=120.0,
        )
        if status != 200:
            raise RuntimeError(f"Warmup failed for {target_model}: HTTP {status} {body[:200]}")

    @modal.enter(snap=True)
    def start_vllm_and_snapshot(self) -> None:
        t0 = time.monotonic()
        os.makedirs(HF_CACHE_VOL_PATH, exist_ok=True)
        os.makedirs(VLLM_CACHE_VOL_PATH, exist_ok=True)

        adapter_dir = Path(os.environ.get("ADAPTER_PATH", ADAPTER_VOL_PATH))
        if not adapter_dir.is_dir():
            raise FileNotFoundError(
                f"LoRA adapter directory missing at {adapter_dir}. "
                "Upload it first via: modal volume put sahil-clone-vol "
                "./outputs/gemma4_12b_sahil_v2_lora /adapters/gemma4_12b_sahil_v2_lora"
            )

        self.model_id = os.environ.get("MODEL_ID", MODEL_ID)
        self.lora_name = os.environ.get("LLM_LORA_NAME", LORA_NAME)
        self.api_key = os.environ.get("LLM_ENDPOINT_SECRET", "").strip()

        cmd = [
            "vllm",
            "serve",
            self.model_id,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--quantization",
            "fp8_per_tensor",
            "--safetensors-load-strategy",
            "prefetch",
            "--enforce-eager",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.85",
            "--enable-prefix-caching",
            "--limit-mm-per-prompt",
            '{"image":0,"video":0,"audio":0}',
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            f"{self.lora_name}={adapter_dir}",
            "--served-model-name",
            self.model_id,
        ]
        if self.api_key:
            cmd.extend(["--api-key", self.api_key])

        print("[modal-vllm] Launching:", " ".join(cmd[:16]), "...")
        self.proc = subprocess.Popen(cmd)

        self._wait_for_health(timeout_s=540.0)
        print(f"[modal-vllm] /health ready in {time.monotonic() - t0:.1f}s; running warmup...")

        # Warm both Stage 1 (base) and Stage 2 (LoRA) so Triton kernels are
        # JIT-compiled and captured inside the GPU memory snapshot.
        t_warm = time.monotonic()
        self._warmup_model(self.model_id)
        self._warmup_model(self.lora_name)
        print(
            f"[modal-vllm] Base + LoRA warmup finished in {time.monotonic() - t_warm:.1f}s "
            f"(total pre-snapshot boot: {time.monotonic() - t0:.1f}s). Ready for GPU snapshot."
        )

    @modal.enter(snap=False)
    def after_snapshot_restore(self) -> None:
        t0 = time.monotonic()
        self._wait_for_health(timeout_s=60.0)
        print(f"[modal-vllm] Restored from GPU snapshot and healthy in {time.monotonic() - t0:.2f}s.")

    @modal.web_server(port=VLLM_PORT, startup_timeout=600, label=ENDPOINT_LABEL)
    def serve_vllm(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("vLLM subprocess is not running")

    @modal.exit()
    def stop_vllm(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
