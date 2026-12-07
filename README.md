# sahil.gg — 2-Stage Generative UI AI Clone Portfolio

An interactive DM-style personal portfolio powered by a **single-GPU 2-Stage PEFT LoRA** architecture on **`google/gemma-4-12B-it`**:

- **Stage 1 (Base Router, `model.disable_adapter()`):** Un-finetuned Gemma 4 12B routes strict JSON tool calls + selective Instagram-style emoji reactions with zero LoRA drift.
- **Stage 2 (Sahil Voice LoRA, adapter ON):** Re-enables a custom `r=16` LoRA fine-tuned on 2024+ personal DMs + grounded portfolio data to reply in burst-texting style grounded strictly in `<context>`, while driving a lip-synced 16-bit Pixel Sahil avatar.

## Production Split Architecture (Vercel + Modal + Neon)
- **Vercel (`sahil.gg`):** Serves the static frontend + lightweight FastAPI backend (`api/index.py`, ~15 MB CPU-only, zero PyTorch!). Handles page loads, Guestbook, Ping Real Sahil, Date Pass bridge, Media poster API, and photos/video with **\$0 GPU usage** and **<100ms** global loads.
- **Modal (`modal_app.py`):** Runs **only** **vLLM** (`--quantization fp8 --enable-lora --enable-prefix-caching`) on an L4 GPU exposing an OpenAI-compatible `/v1/chat/completions` server (`model="google/gemma-4-12B-it"` for Stage 1 Router, `model="sahil"` for Stage 2 Voice LoRA), waking only when a visitor chats, runs Base vs. LoRA Split, or plays the Mini Turing Test (`scaledown_window=300` → \$0 when idle).
- **Neon Postgres (`DATABASE_URL`):** Persists Guestbook entries & Direct Pings in production (automatically uses local SQLite `webapp/guestbook.db` during local dev).

---

## Local Development

```powershell
# 1. Install dependencies (Python 3.12+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r webapp\requirements.txt

# 2. Fast UI test without GPU (mock mode)
python webapp\server.py --mock

# 3. Full local GPU mode (4-bit NF4, ~9-10 GB VRAM)
python webapp\server.py --adapter .\outputs\gemma4_12b_sahil_v2_lora
```

Open `http://127.0.0.1:8000`.

---

## Deploying to Vercel + Modal + Neon (`sahil.gg`)

### Step 1: Deploy the GPU LLM Endpoint on Modal
```powershell
pip install modal
modal setup
modal volume create sahil-clone-vol
modal volume put sahil-clone-vol .\outputs\gemma4_12b_sahil_v2_lora /adapters/gemma4_12b_sahil_v2_lora
```
Create a Modal Secret named `sahil-llm-secrets` with `LLM_ENDPOINT_SECRET` (any long random string) and optional `HF_TOKEN`, then run:
```powershell
modal deploy modal_app.py
```
Copy the printed `https://...modal.run` URL.

### Step 2: Deploy Frontend + Backend to Vercel (or via Deploy Button)
Import this GitHub repo into Vercel (uses root `requirements.txt`, `vercel.json`, and `api/index.py` automatically) and set these environment variables:
- `LLM_ENDPOINT_URL` — your Modal URL from Step 1
- `LLM_ENDPOINT_SECRET` — exact same secret as `sahil-llm-secrets`
- `DATABASE_URL` — your Neon Postgres connection string
- `DATE_BRIDGE_URL=https://date.sahil.gg` + `DATE_BRIDGE_SECRET` *(matching `CLONE_BRIDGE_SECRET` on `date.sahil.gg`)*
- Optional: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DISCORD_WEBHOOK_URL`, `DISCORD_USER_ID`

*(Even before setting `LLM_ENDPOINT_URL`, Vercel deploys cleanly in mock mode so you can preview the site immediately!)*

---

## Privacy Note
`.gitignore` and `.vercelignore` explicitly exclude all raw chat exports, `dataset/`, `dataset_v2/`, `threads_summary.csv`, `outputs/` (private LoRA weights), `.env`, and local SQLite DB files.
