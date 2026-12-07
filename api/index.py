"""Vercel Python ASGI entrypoint for sahil.gg.

Runs the full sahil.gg frontend + lightweight FastAPI backend on Vercel (CPU-only):
  - When `LLM_ENDPOINT_URL` is configured, delegates LLM calls to Modal GPU (`RemoteModalEngine`).
  - When `LLM_ENDPOINT_URL` is not yet set, falls back cleanly to `MockEngine` so the UI
    can still be previewed live immediately after deploying.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WEBAPP_DIR = ROOT_DIR / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import server

_llm_url = (os.environ.get("LLM_ENDPOINT_URL") or "").strip()
_llm_secret = (os.environ.get("LLM_ENDPOINT_SECRET") or "").strip()
_force_mock = os.environ.get("MOCK_MODE", "").strip().lower() in {"1", "true", "yes"}

app = server.create_app(
    mock=_force_mock or not bool(_llm_url),
    llm_endpoint_url=_llm_url or None,
    llm_endpoint_secret=_llm_secret or None,
)
