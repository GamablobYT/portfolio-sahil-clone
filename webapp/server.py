"""2-Stage FastAPI + Generative UI Portfolio Server for Sahil's Clone.

Architecture (Single GPU, Zero Extra VRAM):
  - Base `Qwen/Qwen3-8B` loaded in 4-bit NF4 (BF16 compute) with Sahil's LoRA
    adapter attached via PEFT.
  - Stage 1 (Tool Router): Runs with `model.disable_adapter()` (greedy decoding,
    JSON-only output) to select 0..2 portfolio tools — skipped completely when a
    visitor clicks a premade prompt chip (`premade_tool`).
  - Stage 2 (Voice LoRA): Runs with adapter enabled, injecting `<context>` from
    Stage 1 tool results into the exact v2 system prompt contract, streaming
    live tokens (`TextIteratorStreamer` on GPU, chunked streaming in `--mock`)
    to drive the CRT Pixel Sahil talking head while emitting `reaction`,
    `bubble`, and `done` SSE events.

Usage:
    # Fast mock mode (no GPU / model loading):
    python server.py --mock

    # Full GPU mode with trained LoRA adapter:
    python server.py --adapter ../outputs/qwen3_8b_sahil_qlora/final_adapter
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import html as html_lib
import json
import mimetypes
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, AsyncGenerator, Iterator

# Disable transformers 5.x Hub Triton/Liger auto-kernels on Windows BEFORE importing transformers
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Ensure `tools.py` is importable whether launched from repo root or `webapp/`
WEBAPP_DIR = Path(__file__).resolve().parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import guestbook
import telemetry
import tools

# Ensure Windows serves .jfif with the proper image MIME type
mimetypes.add_type("image/jpeg", ".jfif")

STATIC_DIR = WEBAPP_DIR / "static"
DEFAULT_MODEL_ID = os.environ.get("MODEL_ID", "google/gemma-4-12B-it")
DEFAULT_ADAPTER_PATH = os.environ.get(
    "ADAPTER_PATH",
    str((WEBAPP_DIR.parent / "outputs" / "gemma4_12b_sahil_v2_lora").resolve()),
)

# ---------------------------------------------------------------------------
# EXACT SHARED SYSTEM PROMPT CONTRACT (matches v2 training pipeline)
# ---------------------------------------------------------------------------
BASE_SYSTEM_PROMPT = (
    "You are Sahil. Reply naturally in your own texting style. "
    "Separate rapid back-to-back messages with newlines. "
    "User messages are numbered [1], [2], etc. "
    "When a message warrants a reaction, start your reply with [react <n>: <emoji>] on its own line."
)

CONTEXT_INSTRUCTIONS = (
    "Use ONLY the facts inside <context> below when talking about your bio, projects, "
    "work experience, photos, likes, or contact info. Never invent companies, projects, "
    "hobbies, or personal details not listed there. The UI is already showing cards for "
    "this info, so react and talk about it naturally without repeating every bullet word-for-word."
)

ROUTER_SYSTEM_PROMPT = """You are a strict JSON tool & reaction router for Sahil Manchanda's interactive DM portfolio.
Decide:
1. Which portfolio tools (if any) are needed to answer the visitor's latest message.
2. Whether the visitor's message genuinely warrants an Instagram-style emoji reaction from Sahil.

Available tools:
1. get_bio() -> Sahil's basic bio, age, location, headline, status, what he's looking for.
2. get_projects(featured_only: bool = false, query: string | null = null) -> Sahil's projects (Conversational Clone Portfolio, Far Lantern AI game, Deploy Button). Use `query` when the visitor asks about a specific project or tech.
3. get_experience() -> Work history (Nagarro, TCS Research), education (Thapar), and skills / tech stack.
4. get_photos(category: string | null = null) -> Photos of Sahil (selfie, bear onesie, Instagram pfp).
5. get_vibe(section: "shows" | "games" | "music" | "likes_dislikes" | "fun_facts" | "all" = "all") -> Personal vibe & interests. ALWAYS pass the narrowest matching `section`:
   - "shows" for watching something, movies, TV shows, series, anime
   - "games" for video games, gaming, what to play
   - "music" for music, songs, kpop, artists, bands, listening
   - "fun_facts" for fun facts, trivia, lore
   - "likes_dislikes" for general likes, dislikes, pet peeves, obsessions
   - "all" ONLY for broad questions like "what are you into outside tech?" or "what's your vibe?"
6. get_contact() -> Email, Instagram, X/Twitter, GitHub, LinkedIn, websites, best way to reach Sahil.
7. create_date_invite(instagram_username: string | null = null, suggested_activity: string | null = null) -> Mint a unique interactive date.sahil.gg Date Pass card for the visitor! Use when the visitor asks for a date, hangout invite, or date.sahil.gg link. Pass `instagram_username` if they already gave their handle, otherwise pass `null` so the card asks them directly.
8. inspect_pipeline() -> Live 2-Stage LoRA X-Ray card showing how this AI clone works under the hood (Stage 1 base router vs Stage 2 Sahil Voice LoRA). Use when the visitor asks how the clone/site/LoRA/AI works technically.
9. open_guestbook() -> Interactive SQLite Guestbook card where the visitor can sign a note for Sahil or read past visitor notes. Use when they ask to sign the guestbook, leave a note/message, or see visitor notes.
10. compare_lora(prompt: string | null = null) -> Live side-by-side comparison card running un-finetuned Base Gemma 4 vs Sahil's fine-tuned LoRA on any prompt. Use when the visitor asks to compare base vs LoRA, test the fine-tune difference, or prove it's a real LoRA.
11. ping_sahil(reason: "hiring" | "collab" | "hello" | "date" = "hello") -> Direct escalation card to ping the real Sahil (Telegram/Discord + SQLite) with optional chat summary. Use when the visitor explicitly wants to talk to/ping the real Sahil, send a job/collab inquiry, or reach the human Sahil directly.
12. play_turing() -> Interactive 3-round Mini Turing Test ("Spot the Real Sahil") game using safe curated real Sahil replies vs live LoRA replies. Use when the visitor asks to play the Turing test or guess real vs AI Sahil.

Reaction rules (BE SELECTIVE — default to `null` for ~80% of messages!):
- Set `"reaction": null` for normal questions, simple greetings ("yo", "hey", "hi", "wyd"), neutral portfolio requests ("show me your projects", "what's your email"), or plain replies ("ok", "cool", "nice").
- ONLY set `"reaction": {"bubble": <1-based bubble number>, "emoji": "<emoji>"}` when a message genuinely merits a reaction, using ONLY Sahil's real IG reaction emojis:
  - "❤️" -> warm compliments, sweet/wholesome praise, genuine love for his work
  - "💀" -> genuinely funny jokes, memes, witty roast/banter
  - "🥴" -> goofy, chaotic, teasing, or playfully unhinged remarks
  - "😮" -> wild, surprising, or genuinely impressive news/facts
  - "😔" -> sad, unlucky, or sympathetic moments
  - "😭" -> dramatic crying-laughing or relatable pain
  - "🙏" -> heartfelt thanks or polite favors
  - "🔥" -> hype about an awesome idea, project, or shared favorite

Output rules:
- Return ONLY valid JSON matching: {"tools": [{"name": "<tool_name>", "args": {}}], "reaction": null}
  or with a reaction: {"tools": [], "reaction": {"bubble": 1, "emoji": "💀"}}
- NEVER call get_vibe(section="likes_dislikes") just because the visitor said "I love X" or "I like Y" — only use "likes_dislikes" when they explicitly ask about Sahil's general likes, dislikes, or pet peeves.
- Choose at most 2 tools. Never invent tool names or extra commentary."""

ALLOWED_REACTION_EMOJIS = {"❤️", "💀", "🥴", "😮", "😔", "😭", "🙏", "👍", "🔥"}
RE_REACT_LINE = re.compile(r"^\[react\s+(\d+):\s*(.+?)\]$", re.IGNORECASE)


def build_system_prompt(context_text: str | None = None) -> str:
    """Build the exact v2 system prompt with or without retrieved `<context>`."""
    if not context_text or not context_text.strip():
        return BASE_SYSTEM_PROMPT
    return (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        f"{CONTEXT_INSTRUCTIONS}\n"
        "<context>\n"
        f"{context_text.strip()}\n"
        "</context>"
    )


def format_user_bubbles(bubbles: list[str]) -> str:
    """Format one or more visitor bubbles into `[1] ...\\n[2] ...`."""
    cleaned = [b.strip() for b in bubbles if b and b.strip()]
    return "\n".join(f"[{idx}] {text}" for idx, text in enumerate(cleaned, start=1))


def parse_reply(reply: str) -> tuple[list[tuple[int, str]], list[str]]:
    """Split a model reply into `(reactions, chat_bubbles)`."""
    reactions: list[tuple[int, str]] = []
    bubbles: list[str] = []
    in_header = True
    for raw_line in reply.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if in_header:
            match = RE_REACT_LINE.match(line)
            if match:
                idx = max(1, int(match.group(1)))
                emoji = match.group(2).strip()
                if emoji:
                    reactions.append((idx, emoji))
                continue
            in_header = False
        bubbles.append(line)
    return reactions, bubbles


def parse_router_output(
    raw_text: str,
    max_bubble_idx: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Robustly extract and validate `(tools, optional_reaction)` from Stage 1 LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return [], None

    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    # Extract the first balanced JSON object `{...}`
    start = text.find("{")
    if start == -1:
        return [], None
    depth = 0
    end = -1
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end == -1:
        return [], None

    try:
        parsed = json.loads(text[start:end])
    except json.JSONDecodeError:
        return [], None

    if not isinstance(parsed, dict):
        return [], None

    validated_tools: list[dict[str, Any]] = []
    raw_tools = parsed.get("tools")
    if isinstance(raw_tools, list):
        seen: set[tuple[str, str]] = set()
        for entry in raw_tools:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or name not in tools.TOOL_REGISTRY:
                continue
            args = entry.get("args")
            if not isinstance(args, dict):
                args = {}
            dedupe_key = (name, json.dumps(args, sort_keys=True))
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            validated_tools.append({"name": name, "args": args})
            if len(validated_tools) >= 2:
                break

    validated_reaction: dict[str, Any] | None = None
    raw_react = parsed.get("reaction")
    if isinstance(raw_react, dict):
        emoji = raw_react.get("emoji")
        if isinstance(emoji, str):
            emoji = emoji.strip()
            if emoji == "❤":
                emoji = "❤️"
            if emoji in ALLOWED_REACTION_EMOJIS:
                try:
                    b_idx = int(raw_react.get("bubble", 1))
                except (TypeError, ValueError):
                    b_idx = 1
                b_idx = min(max(1, b_idx), max(1, max_bubble_idx))
                validated_reaction = {"bubble_index": b_idx, "emoji": emoji}

    return validated_tools, validated_reaction


def parse_router_json(raw_text: str) -> list[dict[str, Any]]:
    """Backwards-compatible wrapper returning only the validated tool list."""
    routed_tools, _ = parse_router_output(raw_text)
    return routed_tools


def sse_event(event: str, payload: dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# Inference Engines (Mock + Real Single-GPU 2-Stage PEFT with Token Streaming)
# ---------------------------------------------------------------------------
class MockEngine:
    """Fast CPU-only mock engine with realistic token streaming for UI testing."""

    mode = "mock"

    def route_tools(
        self,
        user_text: str,
        history: list[dict[str, str]],
        num_bubbles: int = 1,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        low = user_text.lower()
        routed: list[dict[str, Any]] = []

        if any(k in low for k in ["far lantern", "farlantern", "ai game", "tutorial"]):
            routed.append({"name": "get_projects", "args": {"query": "Far Lantern"}})
        elif any(k in low for k in ["deploy button", "deploybutton", "vibe coder"]):
            routed.append({"name": "get_projects", "args": {"query": "Deploy Button"}})
        elif any(k in low for k in ["clone", "lora", "project", "built", "building", "portfolio", "shipped", "work on"]):
            routed.append({"name": "get_projects", "args": {"featured_only": True}})

        if any(k in low for k in ["photo", "pic", "picture", "selfie", "onesie", "bear", "pfp", "look like", "face"]):
            routed.append({"name": "get_photos", "args": {}})

        if any(k in low for k in ["experience", "nagarro", "tcs", "thapar", "college", "resume", "stack", "skill", "job", "work history", "education", "degree"]):
            routed.append({"name": "get_experience", "args": {}})

        # New interactive GenUI triggers
        if any(k in low for k in ["date.sahil.gg", "date pass", "date invite", "ask you out", "go on a date", "date link", "hangout link"]):
            m_at = re.search(r"@([A-Za-z0-9._]{1,30})", user_text)
            routed.append({"name": "create_date_invite", "args": {"instagram_username": m_at.group(1) if m_at else None}})
        elif any(k in low for k in ["guestbook", "leave a note", "sign your", "visitor notes", "sign book"]):
            routed.append({"name": "open_guestbook", "args": {}})
        elif any(k in low for k in ["x-ray", "xray", "how does this work", "how do you work", "under the hood", "pipeline", "architecture", "stage 1", "lora work"]):
            routed.append({"name": "inspect_pipeline", "args": {}})
        elif any(k in low for k in ["compare", "base vs", "lora diff", "vs base", "real lora", "wrapper", "before and after"]):
            routed.append({"name": "compare_lora", "args": {}})
        elif any(k in low for k in ["ping real sahil", "ping sahil", "real sahil", "talk to real", "message real", "hire you", "reach real"]):
            reason = "hiring" if any(k in low for k in ["hire", "role", "job", "recruiter"]) else ("collab" if "collab" in low else "hello")
            routed.append({"name": "ping_sahil", "args": {"reason": reason}})
        elif any(k in low for k in ["turing", "spot the real", "real vs ai", "guess which"]):
            routed.append({"name": "play_turing", "args": {}})

        if any(k in low for k in ["contact", "reach", "email", "mail", "insta", "instagram", "twitter", "github", "linkedin", "dm", "hire"]) and not any(r["name"] == "create_date_invite" for r in routed):
            routed.append({"name": "get_contact", "args": {}})

        # Granular vibe routing (specific section takes precedence over broad "all")
        mentions_farlantern = any(k in low for k in ["far lantern", "farlantern", "ai game"])
        if any(k in low for k in ["watch", "movie", "movies", "show", "shows", "tv", "series", "anime", "film", "horror", "community", "stranger things", "the office", "episode"]):
            routed.append({"name": "get_vibe", "args": {"section": "shows"}})
        elif not mentions_farlantern and any(k in low for k in ["games", "game", "gaming", "play", "gta", "uncharted", "genshin"]):
            routed.append({"name": "get_vibe", "args": {"section": "games"}})
        elif any(k in low for k in ["music", "song", "songs", "kpop", "k-pop", "bts", "artist", "artists", "listen", "playlist", "le sserafim", "illit", "itzy", "moka", "ryujin", "chaewon"]):
            routed.append({"name": "get_vibe", "args": {"section": "music"}})
        elif any(k in low for k in ["fun fact", "fun facts", "facts", "trivia", "hot take"]):
            routed.append({"name": "get_vibe", "args": {"section": "fun_facts"}})
        elif any(k in low for k in ["vibe", "hobby", "hobbies", "outside tech", "interests", "into"]):
            routed.append({"name": "get_vibe", "args": {"section": "all"}})
        elif any(k in low for k in ["dislike", "dislikes", "what do you hate", "what do you like", "likes and dislikes", "obsession", "obsessions", "pet peeve"]):
            routed.append({"name": "get_vibe", "args": {"section": "likes_dislikes"}})

        if any(k in low for k in ["who are you", "about yourself", "about you", "bio", "introduce", "tell me about", "where are you from", "how old"]):
            if not routed:
                routed.append({"name": "get_bio", "args": {}})

        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for item in routed:
            if item["name"] not in seen:
                seen.add(item["name"])
                out.append(item)
            if len(out) >= 2:
                break

        reaction: dict[str, Any] | None = None
        target = max(1, num_bubbles)
        if any(k in low for k in ["love this", "amazing", "awesome", "so cool", "goated", "insane work", "impressed"]):
            reaction = {"bubble_index": target, "emoji": "❤️"}
        elif any(k in low for k in ["lmao", "lmfao", "haha", "bro what", "unhinged", "roast"]):
            reaction = {"bubble_index": target, "emoji": "💀"}
        elif any(k in low for k in ["whoa", "no way", "wait really", "crazy"]):
            reaction = {"bubble_index": target, "emoji": "😮"}

        return out, reaction

    def generate_voice(
        self,
        bubbles: list[str],
        history: list[dict[str, str]],
        context_text: str | None,
        executed_tools: list[str],
    ) -> str:
        low = " ".join(bubbles).lower()
        target_idx = len(bubbles)

        if context_text and context_text.lstrip().startswith("[CARD INTERACTION"):
            ctx_up = context_text.upper()
            if "DATE PASS MINTED" in ctx_up:
                return "oh bet date pass locked in 😏\nopen that date.sahil.gg link whenever yoo're ready"
            if "GUESTBOOK SIGNED" in ctx_up:
                return "ayy appreciate you signing the guestbook fr\ngonna go read that later lol"
            if "PING SENT" in ctx_up:
                return "sent it straight to real me\nhe'll check it whenever he's off his phone lol"
            if "TURING TEST FINISHED" in ctx_up:
                if "FOOLED THEM 0/" in ctx_up:
                    return "wait you actually spotted real me every single round??\nokay respect you know my texting style too well 😭"
                return "lmaooo my clone actually got you\ni told you the lora picks up my vibe fr 💀"
            return "niceee saw that 👀"

        if "create_date_invite" in executed_tools:
            if "Minted a unique holographic Date Pass" in (context_text or ""):
                return (
                    f"[react {target_idx}: 🥴]\n"
                    "minted yor holographic date pass above :0\n"
                    "copy the link or pop it open on date.sahil.gg whenever yoo wanna plan something"
                )
            return (
                "drop yor instagram @handle in the date pass card above :0\n"
                "i'll mint yoo a unique holographic date.sahil.gg link right here"
            )
        if "inspect_pipeline" in executed_tools:
            return (
                "threw the live 2-stage xray above :0\n"
                "stage 1 disables my lora so base gemma 4 routes json tools + reactions cleanly, then stage 2 flips my lora back on to text like me"
            )
        if "open_guestbook" in executed_tools:
            return (
                "guestbook is open right above!\n"
                "drop yor name + a note (saved straight to neon postgres)"
            )
        if "compare_lora" in executed_tools:
            return (
                "try any prompt in the split card above :0\n"
                "left is un-finetuned base gemma 4, right is my lora — you'll see the difference immediately"
            )
        if "ping_sahil" in executed_tools:
            return (
                "dropped the direct ping card above!\n"
                "fill that in and it'll ping real sahil (and yoo can attach a quick summary of our chat too)"
            )
        if "play_turing" in executed_tools:
            return (
                "alr let's see if yoo can actually tell real me apart from the clone :0\n"
                "3 quick rounds above, no cheating"
            )
        if "get_photos" in executed_tools:
            return (
                f"[react {target_idx}: 🥴]\n"
                "here yoo go lmao\n"
                "pls look at the instagram pfp one\n"
                "it looks so goofy when it's cropped in a circle 😭\n"
                "and yeah i genuinely wore that bear onesie to college"
            )
        if "get_projects" in executed_tools:
            if "far lantern" in low or "farlantern" in low:
                return (
                    f"[react {target_idx}: 🔥]\n"
                    "far lantern is my baby fr\n"
                    "been grinding on it for months — full weather effects, minigames, turn based combat, 2d world, all of it\n"
                    "you can literally preview it right above or toggle over to the interactive tutorial"
                )
            if "deploy button" in low or "deploybutton" in low:
                return (
                    "deploy button is basically so vibe coders stop burning tokens just trying to ship their app\n"
                    "once you onboard a repo it drops you into a 3d rocket launch thing lmao\n"
                    "dealing with every weird folder structure & stack combo nearly fried my brain tho"
                )
            return (
                f"[react {target_idx}: 👀]\n"
                "dropped my main 3 right above\n"
                "far lantern has a live preview + tutorial right in the card — actually feels like a real game not just a text box\n"
                "and this whole chat clone itself was way harder to clean than i thought lol\n"
                "click around or ask if you wanna hear the lore"
            )
        if "get_bio" in executed_tools:
            return (
                "yo i'm sahil (friends call me saheli sometimes lmao)\n"
                "23, based in gurgaon, currently either building far lantern & deploy button or trying to figure out how to retire early\n"
                "open to swe / ai engineering roles, startup stuff, or just yapping tbh"
            )
        if "get_experience" in executed_tools:
            return (
                "right now i'm an engineer at nagarro building full-stack ai stuff — made an ai recruiting platform with a live voice interviewer that lets a human co-interviewer jump in & take over\n"
                "before that interned at tcs research at iit delhi doing robotics web apps\n"
                "and graduated from thapar in 2025 where i mostly just had fun lol"
            )
        if "get_vibe" in executed_tools:
            ctx_upper = (context_text or "").upper()
            if "[SHOWS & MOVIES]" in ctx_upper:
                return (
                    f"[react {target_idx}: 🍿]\n"
                    "ooh yes down\n"
                    "community is peak comedy — literally where the pixel head idea came from lol\n"
                    "stranger things & the office are classics too, or literally any good horror/mystery show or movie"
                )
            if "[GAMES]" in ctx_upper:
                return (
                    f"[react {target_idx}: 🎮]\n"
                    "waiting on gta 6 like my life depends on it fr\n"
                    "other than that gta v, uncharted, and genshin impact are my go-tos"
                )
            if "[MUSIC ROTATION]" in ctx_upper:
                return (
                    f"[react {target_idx}: 🎧]\n"
                    "my playlist is mostly kpop + chaotic range tbh\n"
                    "heavy on bts, txt, le sserafim, illit, itzy, plus ren, mico, and michael jackson\n"
                    "basically anything happy sounding hits"
                )
            if "[FUN FACTS]" in ctx_upper:
                return (
                    f"[react {target_idx}: 💀]\n"
                    "dropped the lore above lmao\n"
                    "yes i actually auditioned for bighit in 2020 and yes i wore an akatsuki cloak + bear onesie to college"
                )
            if "[LIKES & DISLIKES]" in ctx_upper:
                return (
                    "huge on horror, anime, kpop, gaming, fantasy, and people who actually care about the convo\n"
                    "zero tolerance for corporate buzzwords, pretentious vibes, or the idea of working till 60"
                )
            return (
                f"[react {target_idx}: 😈]\n"
                "heavy into kpop, horror, anime, gaming, and wanting to go on random adventures\n"
                "fun fact i was full delulu in 2020 and literally auditioned for bighit (now hybe — ass rebranding)\n"
                "also if you hate corporate buzzwords we'll get along great"
            )
        if "get_contact" in executed_tools:
            return (
                "instagram is honestly the fastest way to catch me\n"
                "x or email works great too — dropped both my emails above so you can just click copy\n"
                "i check linkedin way less often fair warning lol"
            )

        if any(g in low for g in ["hi", "hey", "yo", "hello", "sup", "wassup"]):
            return (
                f"[react {target_idx}: 👋]\n"
                "yooo what's good\n"
                "you can ask me about my projects, experience, photos, or just chat normally"
            )
        if len(bubbles) > 1:
            return (
                f"[react 1: 😂]\n"
                "bro sent a whole burst\n"
                "respect honestly that's literally how i text too\n"
                "what's on your mind — wanna see what i'm building or just yapping?"
            )
        return (
            "haha fair enough\n"
            "btw i'm running in local mock mode rn so my brain is on low power 💀\n"
            "try clicking one of the prompt chips below or ask about far lantern, my photos, or my stack!"
        )

    def stream_voice(
        self,
        bubbles: list[str],
        history: list[dict[str, str]],
        context_text: str | None,
        executed_tools: list[str],
        executed_labels: list[str] | None = None,
        cards_just_shown: bool = True,
    ) -> Iterator[str]:
        """Yield realistic token-sized chunks so Pixel Sahil lip-syncs live."""
        full = self.generate_voice(bubbles, history, context_text, executed_tools)
        # Split into word/whitespace/newline chunks roughly matching LLM BPE tokens
        tokens = re.findall(r"\n|[^\s\n]+|\s+", full)
        for tok in tokens:
            yield tok
            time.sleep(0.022 if tok != "\n" else 0.05)

    def generate_comparison(self, prompt_text: str) -> dict[str, Any]:
        low = (prompt_text or "").lower()
        if "wyd" in low:
            base = "Hello! I'm currently working on some software engineering projects and relaxing at home. How can I assist you today?"
            lora = "nothing much\njust working on far lantern rn\nwbu :0"
        elif any(k in low for k in ["kya chal", "aajkal", "bhai"]):
            base = "Namaste! Everything is going well these days. I have been staying productive with work and personal projects. How are things with you?"
            lora = "bas wahi grind chal raha hai\nthak gaya hun thoda :/\ntu bata kya scene"
        elif any(k in low for k in ["movie", "watch"]):
            base = "I would love to watch a movie! Some great recommendations are Community, Stranger Things, or a thriller film. What genre are you in the mood for?"
            lora = "ooh yess\nany good horror or mystery movie works\n(ya phir community rewatch lol)"
        elif any(k in low for k in ["tired", "sleep"]):
            base = "I'm sorry to hear you're feeling tired! Make sure you stay hydrated and get plenty of rest tonight so you feel refreshed tomorrow."
            lora = "us moment :/\ngo slep pls\nkal dekh lenge baki"
        else:
            base = f"That's a really interesting thought! I'd be happy to chat more about \"{prompt_text[:60]}\" whenever you'd like."
            lora = "wait fr??\nthat actually sounds kinda fun :0\ntel me mor"
        time.sleep(0.18)
        return {
            "prompt": prompt_text,
            "base_reply": base,
            "lora_reply": lora,
            "base_ms": 110,
            "lora_ms": 115,
            "model_id": DEFAULT_MODEL_ID,
            "mode": self.mode,
        }

    def generate_turing_clone(self, context_turns: list[dict[str, Any]]) -> str:
        flat = " ".join(
            b for t in context_turns for b in (t.get("bubbles") or [])
        ).lower()
        if "figma" in flat:
            return "figma to design ke liye hota hai na\ncoding ke liye cursor ya flutter try kar"
        if "enhypen" in flat:
            return "same tbh\ni only know like 2 members anymore lol"
        if "virgin suicides" in flat:
            return "nope\nis it actually good¿?"
        if "boba" in flat:
            return "hazelnut boba sounds v good :0\ni've never tried hazelnut one"
        if "agnostic" in flat:
            return "probably agnostic\nlike idk what's out there tbh"
        if "mufasa" in flat:
            return "done lol\nmain jaga dunga agar so gaye to"
        if "butter chicken" in flat:
            return "nahi non veg hun\nab mujhe bhi craving hone lagi 🙏"
        if "genshin" in flat and "khelna" in flat:
            return "haan yaar bohot zyada grinding ho gayi ab\nmera bhi same haal hai"
        if "youtube video" in flat:
            return "ooh haan youtube guides are way easier\nbut thoda boring lagta hai"
        if "baarish" in flat:
            return "yahan bhi kal se baarish ho rahi hai :0\nweather finally accha hua"
        if "diplomatic" in flat or "powerful tools" in flat:
            return "fair point tbh\npeople definitely misuse it way too much"
        if "underrated" in flat:
            return "nahh it's huge outside india\njust not talked about much here"
        return "wait fr??\nthat's actually kinda funny :0"


def detect_base_model_from_adapter(adapter_dir: Path, fallback: str) -> str:
    """Read `base_model_name_or_path` from adapter_config.json so Gemma 4 & Qwen adapters both auto-load."""
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.is_file():
        try:
            base = json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if isinstance(base, str) and base.strip():
                return base.strip()
        except Exception:
            pass
    return fallback


class QwenLoRAEngine:
    """Single-GPU 2-Stage Engine supporting Gemma 4 12B, Qwen 3/3.5, and any PEFT LoRA adapter."""

    mode = "gpu"

    def __init__(self, model_id: str | None, adapter_path: str) -> None:
        import torch
        from peft import PeftModel
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
            TextIteratorStreamer,
        )

        self.torch = torch
        self.TextIteratorStreamer = TextIteratorStreamer
        self.lock = threading.Lock()

        adapter_dir = Path(adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(
                f"LoRA adapter directory not found at: {adapter_dir}. "
                "Pass --adapter <path> or run with --mock."
            )

        resolved_model_id = model_id or detect_base_model_from_adapter(adapter_dir, DEFAULT_MODEL_ID)
        self.model_id = resolved_model_id

        cfg = AutoConfig.from_pretrained(resolved_model_id)
        is_multimodal = "gemma4" in cfg.model_type.lower() or hasattr(cfg, "vision_config")
        model_cls = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM

        print(f"[GPU] Loading {resolved_model_id} ({model_cls.__name__}) in 4-bit NF4 (BF16 compute)...")
        tok = AutoTokenizer.from_pretrained(str(adapter_dir))
        if not getattr(tok, "chat_template", None):
            proc = AutoProcessor.from_pretrained(resolved_model_id)
            if getattr(proc, "tokenizer", None) is not None:
                tok = proc.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.tokenizer = tok

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = model_cls.from_pretrained(
            resolved_model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        print(f"[GPU] Attaching LoRA adapter from: {adapter_dir}")
        self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        self.model.eval()
        print(f"[GPU] Model ready ({resolved_model_id} — 2-stage adapter toggling + live token streaming active).")

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def route_tools(
        self,
        user_text: str,
        history: list[dict[str, str]],
        num_bubbles: int = 1,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Stage 1: Disable LoRA adapter and use base model as a strict JSON tool + reaction router."""
        recent_ctx_lines: list[str] = []
        for msg in history[-4:]:
            role = msg.get("role", "")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                recent_ctx_lines.append(f"{role.upper()}: {content[:240]}")

        router_user_prompt = ""
        if recent_ctx_lines:
            router_user_prompt += "Recent conversation:\n" + "\n".join(recent_ctx_lines) + "\n\n"
        router_user_prompt += f"Latest visitor message:\n{user_text}\n\nReturn JSON only:"

        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": router_user_prompt},
        ]

        prompt = self._render_prompt(messages)

        with self.lock:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with self.model.disable_adapter(), self.torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
            raw_router_out = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        return parse_router_output(raw_router_out, max_bubble_idx=num_bubbles)

    def stream_voice(
        self,
        bubbles: list[str],
        history: list[dict[str, str]],
        context_text: str | None,
        executed_tools: list[str],
        executed_labels: list[str] | None = None,
        cards_just_shown: bool = True,
    ) -> Iterator[str]:
        """Stage 2: Enable LoRA adapter and stream tokens live via TextIteratorStreamer."""
        has_context = bool(context_text and context_text.strip())
        system_prompt = build_system_prompt(context_text)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        for msg in history[-12:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        formatted_user = format_user_bubbles(bubbles)
        # Stronger turn-local grounding cue (NOT persisted to visible chat history!)
        if has_context:
            card_labels = ", ".join(executed_labels or executed_tools or ["portfolio"])
            if (context_text or "").lstrip().startswith("[CARD INTERACTION"):
                formatted_user = (
                    f"{formatted_user}\n"
                    "(Note to Sahil: The visitor just completed an interactive card action described in <context>. "
                    "React naturally in 1-2 short casual bubbles directly to what they just did. "
                    "Do NOT invent any facts not in <context>.)"
                )
            elif cards_just_shown:
                formatted_user = (
                    f"{formatted_user}\n"
                    f"(Note to Sahil: The portfolio UI just displayed your {card_labels} card to the visitor "
                    "with the exact info in <context>. Briefly acknowledge that it's shown, "
                    "comment naturally on 1-2 specific items from <context>, and optionally ask them a short "
                    "follow-up question. Do NOT invent any companies, shows, games, or facts not in <context>.)"
                )
            else:
                formatted_user = (
                    f"{formatted_user}\n"
                    f"(Note to Sahil: The visitor already saw your {card_labels} card earlier in this chat. "
                    "Continue chatting naturally using ONLY the facts in <context> without re-introducing the card. "
                    "Do NOT invent any companies, shows, games, or facts not in <context>.)"
                )
        messages.append({"role": "user", "content": formatted_user})

        prompt = self._render_prompt(messages)

        streamer = self.TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_error: list[BaseException] = []
        temperature = 0.62 if has_context else 0.78

        def _run_generate() -> None:
            try:
                with self.lock:
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                    with self.torch.no_grad():
                        self.model.generate(
                            **inputs,
                            max_new_tokens=180,
                            do_sample=True,
                            temperature=temperature,
                            top_p=0.9,
                            repetition_penalty=1.08,
                            pad_token_id=self.tokenizer.eos_token_id,
                            streamer=streamer,
                        )
            except BaseException as exc:
                gen_error.append(exc)
                streamer.end()

        worker = threading.Thread(target=_run_generate, daemon=True)
        worker.start()

        for text_chunk in streamer:
            if text_chunk:
                yield text_chunk

        worker.join()
        if gen_error:
            raise gen_error[0]

    def generate_comparison(self, prompt_text: str) -> dict[str, Any]:
        """Run the exact same prompt through Base Gemma 4 (adapter OFF) vs Sahil LoRA (adapter ON)."""
        formatted = format_user_bubbles([prompt_text])
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": formatted},
        ]
        rendered = self._render_prompt(messages)

        with self.lock:
            inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
            in_len = inputs["input_ids"].shape[1]

            t0 = time.perf_counter()
            with self.model.disable_adapter(), self.torch.no_grad():
                base_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=110,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.9,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            base_ms = int((time.perf_counter() - t0) * 1000)
            base_reply = self.tokenizer.decode(base_ids[0][in_len:], skip_special_tokens=True).strip()

            t1 = time.perf_counter()
            with self.torch.no_grad():
                lora_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=110,
                    do_sample=True,
                    temperature=0.78,
                    top_p=0.9,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            lora_ms = int((time.perf_counter() - t1) * 1000)
            lora_raw = self.tokenizer.decode(lora_ids[0][in_len:], skip_special_tokens=True).strip()

        _, lora_bubbles = parse_reply(lora_raw)
        lora_clean = "\n".join(lora_bubbles) if lora_bubbles else lora_raw
        return {
            "prompt": prompt_text,
            "base_reply": base_reply,
            "lora_reply": lora_clean,
            "base_ms": base_ms,
            "lora_ms": lora_ms,
            "model_id": self.model_id,
            "mode": self.mode,
        }

    def generate_turing_clone(self, context_turns: list[dict[str, Any]]) -> str:
        """Generate a live Sahil LoRA reply given the full curated multi-turn context."""
        messages: list[dict[str, str]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
        for turn in context_turns:
            role = turn.get("role")
            bubbles = [str(b).strip() for b in (turn.get("bubbles") or []) if str(b).strip()]
            if not bubbles:
                continue
            if role == "user":
                messages.append({"role": "user", "content": format_user_bubbles(bubbles)})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": "\n".join(bubbles)})

        rendered = self._render_prompt(messages)
        with self.lock:
            inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
            in_len = inputs["input_ids"].shape[1]
            with self.torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.78,
                    top_p=0.9,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
        _, bubbles = parse_reply(raw)
        return "\n".join(bubbles) if bubbles else raw


class RemoteModalEngine:
    """Lightweight stdlib OpenAI-compatible HTTP client for Modal + vLLM (FP8 + Dynamic LoRA).

    Runs cleanly on CPU-only serverless platforms (Vercel) with zero PyTorch / CUDA / httpx deps:
      - Stage 1 (Router) uses `model=base_model_id` (un-finetuned Gemma 4 12B, LoRA OFF).
      - Stage 2 (Voice)  uses `model=lora_name` (`"sahil"`, Sahil's r=16 LoRA ON).
      - Base vs. LoRA Split runs both concurrently in parallel via vLLM continuous batching!
    """

    mode = "vllm"

    def __init__(
        self,
        endpoint_url: str,
        secret: str = "",
        model_id: str | None = None,
        lora_name: str | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.strip().rstrip("/")
        self.secret = (secret or "").strip()
        self.model_id = (model_id or DEFAULT_MODEL_ID).strip()
        self.lora_name = (lora_name or os.environ.get("LLM_LORA_NAME") or "sahil").strip()

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "SahilGG/1.0",
        }
        if self.secret:
            hdrs["Authorization"] = f"Bearer {self.secret}"
        return hdrs

    def _urlopen(self, req: urllib.request.Request, timeout: float = 180.0):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, ssl.SSLError) as exc:
            reason = getattr(exc, "reason", exc)
            if "CERTIFICATE_VERIFY_FAILED" in f"{exc} {reason}" or isinstance(reason, ssl.SSLCertVerificationError):
                return urllib.request.urlopen(req, timeout=timeout, context=ssl._create_unverified_context())
            raise

    def _chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float = 0.9,
        repetition_penalty: float | None = None,
        timeout: float = 180.0,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if temperature > 0:
            payload["top_p"] = top_p
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty

        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with self._urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = (data or {}).get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()

    def warmup(self) -> bool:
        """Send a short wakeup ping to Modal's /health (triggers container boot even if still starting)."""
        try:
            req = urllib.request.Request(
                f"{self.endpoint_url}/health",
                headers=self._headers(),
                method="GET",
            )
            with self._urlopen(req, timeout=4.0) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except Exception:
            # Timeout while Modal is cold-starting still successfully triggered the boot!
            return False

    def route_tools(
        self,
        user_text: str,
        history: list[dict[str, str]],
        num_bubbles: int = 1,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        recent_ctx_lines: list[str] = []
        for msg in history[-4:]:
            role = msg.get("role", "")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                recent_ctx_lines.append(f"{role.upper()}: {content[:240]}")

        router_user_prompt = ""
        if recent_ctx_lines:
            router_user_prompt += "Recent conversation:\n" + "\n".join(recent_ctx_lines) + "\n\n"
        router_user_prompt += f"Latest visitor message:\n{user_text}\n\nReturn JSON only:"

        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": router_user_prompt},
        ]
        raw_router_out = self._chat_completion(
            model=self.model_id,
            messages=messages,
            temperature=0.0,
            max_tokens=128,
        )
        return parse_router_output(raw_router_out, max_bubble_idx=num_bubbles)

    def stream_voice(
        self,
        bubbles: list[str],
        history: list[dict[str, str]],
        context_text: str | None,
        executed_tools: list[str],
        executed_labels: list[str] | None = None,
        cards_just_shown: bool = True,
    ) -> Iterator[str]:
        import codecs

        has_context = bool(context_text and context_text.strip())
        system_prompt = build_system_prompt(context_text)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        for msg in history[-12:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        formatted_user = format_user_bubbles(bubbles)
        if has_context:
            card_labels = ", ".join(executed_labels or executed_tools or ["portfolio"])
            if (context_text or "").lstrip().startswith("[CARD INTERACTION"):
                formatted_user = (
                    f"{formatted_user}\n"
                    "(Note to Sahil: The visitor just completed an interactive card action described in <context>. "
                    "React naturally in 1-2 short casual bubbles directly to what they just did. "
                    "Do NOT invent any facts not in <context>.)"
                )
            elif cards_just_shown:
                formatted_user = (
                    f"{formatted_user}\n"
                    f"(Note to Sahil: The portfolio UI just displayed your {card_labels} card to the visitor "
                    "with the exact info in <context>. Briefly acknowledge that it's shown, "
                    "comment naturally on 1-2 specific items from <context>, and optionally ask them a short "
                    "follow-up question. Do NOT invent any companies, shows, games, or facts not in <context>.)"
                )
            else:
                formatted_user = (
                    f"{formatted_user}\n"
                    f"(Note to Sahil: The visitor already saw your {card_labels} card earlier in this chat. "
                    "Continue chatting naturally using ONLY the facts in <context> without re-introducing the card. "
                    "Do NOT invent any companies, shows, games, or facts not in <context>.)"
                )
        messages.append({"role": "user", "content": formatted_user})

        temperature = 0.62 if has_context else 0.78
        payload = {
            "model": self.lora_name,
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.9,
            "repetition_penalty": 1.08,
            "max_tokens": 180,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {**self._headers(), "Accept": "text/event-stream"}
        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        sse_buf = ""
        with self._urlopen(req, timeout=180.0) as resp:
            while True:
                raw = resp.read1(256) if hasattr(resp, "read1") else resp.read(256)
                if not raw:
                    break
                sse_buf += decoder.decode(raw, final=False)
                while "\n" in sse_buf:
                    line, sse_buf = sse_buf.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk_obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield str(piece)

    def generate_comparison(self, prompt_text: str) -> dict[str, Any]:
        """Run Base Gemma 4 vs. Sahil LoRA in parallel via vLLM continuous batching!"""
        from concurrent.futures import ThreadPoolExecutor

        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": format_user_bubbles([prompt_text])},
        ]

        def _call(model_name: str, temp: float) -> tuple[str, int]:
            t0 = time.perf_counter()
            out = self._chat_completion(
                model=model_name,
                messages=messages,
                temperature=temp,
                max_tokens=110,
                top_p=0.9,
                repetition_penalty=1.08,
            )
            return out, int((time.perf_counter() - t0) * 1000)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_base = pool.submit(_call, self.model_id, 0.75)
            f_lora = pool.submit(_call, self.lora_name, 0.78)
            base_reply, base_ms = f_base.result()
            lora_raw, lora_ms = f_lora.result()

        _, lora_bubbles = parse_reply(lora_raw)
        return {
            "prompt": prompt_text,
            "base_reply": base_reply,
            "lora_reply": "\n".join(lora_bubbles) if lora_bubbles else lora_raw,
            "base_ms": base_ms,
            "lora_ms": lora_ms,
            "model_id": self.model_id,
            "mode": self.mode,
        }

    def generate_turing_clone(self, context_turns: list[dict[str, Any]]) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
        for turn in context_turns:
            role = turn.get("role")
            bubbles = [str(b).strip() for b in (turn.get("bubbles") or []) if str(b).strip()]
            if not bubbles:
                continue
            if role == "user":
                messages.append({"role": "user", "content": format_user_bubbles(bubbles)})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": "\n".join(bubbles)})

        raw = self._chat_completion(
            model=self.lora_name,
            messages=messages,
            temperature=0.78,
            max_tokens=100,
            top_p=0.9,
            repetition_penalty=1.08,
        )
        _, bubbles = parse_reply(raw)
        return "\n".join(bubbles) if bubbles else raw


# ---------------------------------------------------------------------------
# Backend Cached Media Artwork Resolver (`GET /api/media?q=...&kind=...`)
# ---------------------------------------------------------------------------
MEDIA_CACHE_PATH = (
    Path("/tmp/.media_cache.json")
    if (os.environ.get("VERCEL") == "1" or os.environ.get("VERCEL_ENV"))
    else (WEBAPP_DIR / ".media_cache.json")
)
_MEDIA_CACHE_LOCK = threading.Lock()
_MEDIA_MEM_CACHE: dict[str, dict[str, Any]] = {}
_MEDIA_DISK_LOADED = False

_MEDIA_USER_AGENT = "SahilPortfolioBot/1.0 (+https://farlantern.ai)"

_GAME_WIKI_HINTS: dict[str, str] = {
    "gta 6": "Grand Theft Auto VI",
    "gta v": "Grand Theft Auto V",
    "uncharted": "Uncharted 4: A Thief's End",
    "genshin impact": "Genshin Impact",
}

_SHOW_WIKI_HINTS: dict[str, str] = {
    "community": "Community (TV series)",
    "stranger things": "Stranger Things",
    "the office": "The Office (American TV series)",
    "the mentalist": "The Mentalist",
}

# Movies inside Shows & Movies — resolve directly via Wikipedia film posters
# (TVMaze only indexes TV shows and can match unrelated shows like Korean "Welcome")
_MOVIE_WIKI_HINTS: dict[str, str] = {
    "om shanti om": "Om Shanti Om",
    "welcome": "Welcome (2007 film)",
    "shrek": "Shrek",
    "lord of the rings": "The Lord of the Rings: The Fellowship of the Ring",
    "harry potter": "Harry Potter and the Philosopher's Stone (film)",
}

_IDOL_COMMONS_HINTS: dict[str, dict[str, str]] = {
    "ryujin": {
        "search": "Shin Ryujin ITZY",
        "subtitle": "Main dancer & rapper of ITZY",
    },
    "moka": {
        "search": "Moka ILLIT",
        "subtitle": "Member of ILLIT",
    },
    "chaewon": {
        "search": "Kim Chaewon Le Sserafim",
        "subtitle": "Leader of LE SSERAFIM",
    },
}

_MUSIC_DEEZER_HINTS: dict[str, str] = {
    "txt": "Tomorrow X Together",
    "mico": "MICO",
    "ren": "Ren",
}

# Ambiguous single-word artist names where Wikipedia's verified portrait beats Deezer search
_MUSIC_PREFER_WIKI: set[str] = {"mico", "ren"}

_MUSIC_WIKI_HINTS: dict[str, str] = {
    "bts": "BTS",
    "mico": "MICO (singer)",
    "ren": "Ren (musician)",
    "michael jackson": "Michael Jackson",
    "txt": "Tomorrow X Together",
    "le sserafim": "Le Sserafim",
    "illit": "Illit",
    "itzy": "Itzy",
}

_RE_HTML_TAGS = re.compile(r"<[^>]+>")


def _ensure_media_cache_loaded() -> None:
    global _MEDIA_DISK_LOADED
    if _MEDIA_DISK_LOADED:
        return
    with _MEDIA_CACHE_LOCK:
        if _MEDIA_DISK_LOADED:
            return
        if MEDIA_CACHE_PATH.is_file():
            try:
                loaded = json.loads(MEDIA_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    _MEDIA_MEM_CACHE.update(loaded)
            except Exception:
                pass
        _MEDIA_DISK_LOADED = True


def _save_media_cache_entry(key: str, value: dict[str, Any]) -> None:
    with _MEDIA_CACHE_LOCK:
        _MEDIA_MEM_CACHE[key] = value
        try:
            MEDIA_CACHE_PATH.write_text(
                json.dumps(_MEDIA_MEM_CACHE, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass


def _http_get_json(url: str, timeout: float = 8.0) -> Any:
    """Fetch JSON via urllib with standard SSL first, falling back only on cert date errors."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _MEDIA_USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, ssl.SSLError) as exc:
        reason = getattr(exc, "reason", exc)
        err_text = f"{exc} {reason}"
        if "CERTIFICATE_VERIFY_FAILED" in err_text or isinstance(reason, ssl.SSLCertVerificationError):
            unverified = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=unverified) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        return None
    except Exception:
        return None


def _clean_summary_text(raw: str | None, max_chars: int = 160) -> str:
    if not raw:
        return ""
    text = html_lib.unescape(_RE_HTML_TAGS.sub(" ", raw))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # Take first sentence if reasonably informative (ignoring abbreviations like "transl.")
    sent_match = re.match(r"^(.+?[.!?])(?:\s|$)", text)
    if sent_match and len(sent_match.group(1)) >= 25 and not sent_match.group(1).lower().endswith("transl."):
        text = sent_match.group(1).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip(" ,;:") + "…"
    return text


def _fetch_wikipedia_media(search_query: str, pithumbsize: int = 480) -> dict[str, Any]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": search_query,
            "gsrlimit": "2",
            "prop": "pageimages|extracts",
            "exintro": "1",
            "explaintext": "1",
            "exsentences": "2",
            "piprop": "thumbnail",
            "pithumbsize": str(pithumbsize),
            "pilicense": "any",
            "format": "json",
        }
    )
    data = _http_get_json(f"https://en.wikipedia.org/w/api.php?{params}")
    pages = (data or {}).get("query", {}).get("pages") or {}
    if not pages:
        return {"image": None, "description": "", "meta": ""}

    ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
    chosen = next((p for p in ordered if p.get("thumbnail", {}).get("source")), ordered[0])
    return {
        "image": (chosen.get("thumbnail") or {}).get("source"),
        "description": _clean_summary_text(chosen.get("extract")),
        "meta": "",
    }


def _fetch_tvmaze_show(query: str) -> dict[str, Any]:
    params = urllib.parse.urlencode({"q": query})
    data = _http_get_json(f"https://api.tvmaze.com/singlesearch/shows?{params}")
    if not isinstance(data, dict):
        return {"image": None, "description": "", "meta": ""}

    img_obj = data.get("image") or {}
    image = img_obj.get("medium") or img_obj.get("original")
    summary = _clean_summary_text(data.get("summary"))
    premiered = str(data.get("premiered") or "")[:4]
    genres = [str(g) for g in (data.get("genres") or [])[:2] if g]
    meta_parts = [p for p in [premiered, " / ".join(genres)] if p]
    return {
        "image": image,
        "description": summary,
        "meta": " · ".join(meta_parts),
    }


def _fetch_wikimedia_commons_portrait(search_query: str) -> str | None:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrlimit": "5",
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "400",
            "format": "json",
            "gsrsearch": search_query,
        }
    )
    data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{params}")
    pages = (data or {}).get("query", {}).get("pages") or {}
    if not pages:
        return None
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
    for page in ordered:
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        url = info.get("thumburl") or info.get("url")
        if url:
            return str(url)
    return None


def _fetch_deezer_artist(search_query: str) -> dict[str, Any]:
    params = urllib.parse.urlencode({"q": search_query, "limit": "8"})
    data = _http_get_json(f"https://api.deezer.com/search/artist?{params}")
    items = (data or {}).get("data") or []
    if not items:
        return {"image": None, "fans": 0}
    target = search_query.strip().lower()
    exact = [a for a in items if str(a.get("name") or "").strip().lower() == target]
    pool = exact if exact else items
    artist = max(pool, key=lambda a: int(a.get("nb_fan") or 0))
    image = artist.get("picture_big") or artist.get("picture_medium") or artist.get("picture")
    return {"image": image, "fans": int(artist.get("nb_fan") or 0)}


def resolve_media_sync(query: str, kind: str) -> dict[str, Any]:
    """Resolve artwork + 1-line summary for shows, games, or music with disk caching."""
    _ensure_media_cache_loaded()

    q_clean = query.strip()
    q_norm = q_clean.lower()
    kind_norm = (kind or "shows").strip().lower()
    if kind_norm in {"shows_or_movies", "show", "movie", "movies"}:
        kind_norm = "shows"
    elif kind_norm in {"game"}:
        kind_norm = "games"

    cache_key = f"{kind_norm}:{q_norm}"
    with _MEDIA_CACHE_LOCK:
        cached = _MEDIA_MEM_CACHE.get(cache_key)
    if cached and (cached.get("image") or cached.get("description")):
        return cached

    result: dict[str, Any] = {
        "query": q_clean,
        "kind": kind_norm,
        "image": None,
        "description": "",
        "meta": "",
        "source": "fallback",
    }

    if kind_norm == "shows":
        movie_wiki = _MOVIE_WIKI_HINTS.get(q_norm)
        if movie_wiki:
            wk = _fetch_wikipedia_media(movie_wiki, pithumbsize=480)
            result.update(
                {
                    "image": wk.get("image"),
                    "description": wk.get("description") or "Film",
                    "meta": "Film",
                    "source": "wikipedia",
                }
            )
        else:
            tv = _fetch_tvmaze_show(q_clean)
            if tv.get("image"):
                result.update(
                    {
                        "image": tv["image"],
                        "description": tv["description"] or "TV Series",
                        "meta": tv["meta"],
                        "source": "tvmaze",
                    }
                )
            else:
                wk = _fetch_wikipedia_media(_SHOW_WIKI_HINTS.get(q_norm, f"{q_clean} film"))
                if not wk.get("image"):
                    wk = _fetch_wikipedia_media(q_clean)
                result.update(
                    {
                        "image": wk.get("image"),
                        "description": wk.get("description") or tv.get("description") or "Show / Movie",
                        "meta": tv.get("meta") or "Show / Film",
                        "source": "wikipedia",
                    }
                )
    elif kind_norm == "games":
        wiki_q = _GAME_WIKI_HINTS.get(q_norm, f"{q_clean} video game")
        wk = _fetch_wikipedia_media(wiki_q, pithumbsize=480)
        result.update(
            {
                "image": wk.get("image"),
                "description": wk.get("description") or "Video game",
                "meta": "Video Game",
                "source": "wikipedia",
            }
        )
    elif kind_norm == "music":
        idol = _IDOL_COMMONS_HINTS.get(q_norm)
        if idol:
            img = _fetch_wikimedia_commons_portrait(idol["search"])
            if not img:
                wk = _fetch_wikipedia_media(idol["search"], pithumbsize=400)
                img = wk.get("image")
            result.update(
                {
                    "image": img,
                    "description": idol["subtitle"],
                    "meta": "K-pop Artist",
                    "source": "wikimedia_commons",
                }
            )
        else:
            deezer_q = _MUSIC_DEEZER_HINTS.get(q_norm, q_clean)
            dz = _fetch_deezer_artist(deezer_q)
            wiki_q = _MUSIC_WIKI_HINTS.get(q_norm, f"{q_clean} musician")
            wk = _fetch_wikipedia_media(wiki_q, pithumbsize=480)
            desc = wk.get("description") or (
                f"{dz['fans']:,} fans on Deezer" if dz.get("fans") else "Music artist"
            )
            prefer_wiki = q_norm in _MUSIC_PREFER_WIKI
            chosen_img = (wk.get("image") or dz.get("image")) if prefer_wiki else (dz.get("image") or wk.get("image"))
            chosen_src = "wikipedia" if (prefer_wiki and wk.get("image")) or not dz.get("image") else "deezer"
            result.update(
                {
                    "image": chosen_img,
                    "description": desc,
                    "meta": "Artist",
                    "source": chosen_src,
                }
            )

    if result.get("image") or result.get("description"):
        _save_media_cache_entry(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# FastAPI Request Schemas & App Factory
# ---------------------------------------------------------------------------
class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str | None = None
    bubbles: list[str] | None = None
    history: list[HistoryMessage] = Field(default_factory=list)
    premade_tool: str | None = None
    premade_args: dict[str, Any] | None = None
    shown_cards: list[str] = Field(default_factory=list)
    skip_router: bool = False
    card_event_context: str | None = None
    skip_voice: bool = False
    session_id: str = ""


class GuestbookCreateRequest(BaseModel):
    name: str
    message: str
    handle: str = ""
    vibe: str = "vibing"


class DateInviteRequest(BaseModel):
    instagram_username: str
    suggested_activity: str = ""


class CompareLoraRequest(BaseModel):
    prompt: str
    session_id: str = ""


class PingSahilRequest(BaseModel):
    name: str
    contact: str
    reason: str = "hello"
    message: str
    include_chat_summary: bool = False
    history: list[HistoryMessage] = Field(default_factory=list)


class TuringRoundRequest(BaseModel):
    seen_ids: list[str] = Field(default_factory=list)
    session_id: str = ""


_ALWAYS_EMIT_CARD_TYPES = {
    "date_invite",
    "xray",
    "guestbook",
    "lora_diff",
    "ping_sahil",
    "turing_test",
}

# Deterministic sidebar clicks on these interactive cards show the card immediately and
# wait for the visitor to complete the interaction before triggering a clone reaction.
_INTERACTIVE_WAIT_TOOLS = {
    "create_date_invite",
    "open_guestbook",
    "ping_sahil",
    "play_turing",
    "compare_lora",
}


_RE_RESHOW = re.compile(
    r"\b(show\s+(?:me\s+)?(?:the\s+|your\s+)?(?:card|list|pics|photos|projects|again)|pull\s+up|again|re-?show)\b",
    re.IGNORECASE,
)


def make_card_key(card_type: str, data: dict[str, Any]) -> str:
    """Stable deduplication key so follow-up chatter doesn't re-render the exact same card."""
    if card_type == "vibe":
        return f"vibe:{(data.get('section') or 'all').strip().lower()}"
    if card_type == "projects":
        q = (data.get("query") or "all").strip().lower()
        return f"projects:{q}"
    if card_type == "photos":
        cat = (data.get("category") or "all").strip().lower()
        return f"photos:{cat}"
    return card_type


def card_already_shown(card_key: str, shown_set: set[str]) -> bool:
    if card_key in shown_set:
        return True
    if card_key.startswith("vibe:") and "vibe:all" in shown_set:
        return True
    if card_key.startswith("projects:") and "projects:all" in shown_set:
        return True
    if card_key.startswith("photos:") and "photos:all" in shown_set:
        return True
    return False


def create_app(
    *,
    mock: bool = False,
    model_id: str | None = None,
    adapter_path: str = DEFAULT_ADAPTER_PATH,
    llm_endpoint_url: str | None = None,
    llm_endpoint_secret: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Sahil Manchanda — Conversational Clone Portfolio")

    remote_url = (llm_endpoint_url or os.environ.get("LLM_ENDPOINT_URL") or "").strip()
    remote_secret = (llm_endpoint_secret or os.environ.get("LLM_ENDPOINT_SECRET") or "").strip()

    engine: MockEngine | RemoteModalEngine | QwenLoRAEngine
    if mock:
        engine = MockEngine()
    elif remote_url:
        engine = RemoteModalEngine(
            endpoint_url=remote_url,
            secret=remote_secret,
            model_id=model_id,
        )
    else:
        engine = QwenLoRAEngine(model_id=model_id, adapter_path=adapter_path)
    app.state.engine = engine

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if tools.PHOTOS_DIR.exists():
        app.mount("/media/photos", StaticFiles(directory=str(tools.PHOTOS_DIR)), name="media_photos")

    @app.get("/")
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/favicon.ico")
    async def serve_favicon() -> FileResponse:
        ico_path = STATIC_DIR / "favicon.ico"
        if not ico_path.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found.")
        return FileResponse(ico_path, media_type="image/x-icon")

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return tools.get_app_config(mode=engine.mode)

    @app.post("/api/warmup")
    async def warmup_endpoint(request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "warmup", friendly_label="warmup checks"
        )
        warm = True
        if isinstance(engine, RemoteModalEngine):
            # Await briefly so Vercel doesn't freeze a background thread before Modal receives the wakeup!
            warm = await asyncio.to_thread(engine.warmup)
        return {"ok": True, "warm": warm, "mode": engine.mode}

    @app.get("/api/media")
    async def get_media(request: Request, q: str, kind: str = "shows") -> dict[str, Any]:
        if not q or not q.strip():
            raise HTTPException(status_code=400, detail="Missing query parameter 'q'.")
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "media", friendly_label="media lookups"
        )
        return await asyncio.to_thread(resolve_media_sync, q, kind)

    @app.get("/api/guestbook")
    async def get_guestbook_entries(limit: int = 24) -> dict[str, Any]:
        entries = await asyncio.to_thread(guestbook.list_entries, limit)
        total = await asyncio.to_thread(guestbook.count_entries)
        return {"entries": entries, "total_count": total}

    @app.post("/api/guestbook")
    async def create_guestbook_entry(req: GuestbookCreateRequest, request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "guestbook", friendly_label="guestbook posts"
        )
        try:
            entry = await asyncio.to_thread(
                guestbook.add_entry, req.name, req.message, req.handle, req.vibe
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        entries = await asyncio.to_thread(guestbook.list_entries, 24)
        total = await asyncio.to_thread(guestbook.count_entries)
        return {"entry": entry, "entries": entries, "total_count": total}

    @app.post("/api/date-invite")
    async def mint_date_invite_endpoint(req: DateInviteRequest, request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "date_invite", friendly_label="date pass requests"
        )
        try:
            return await asyncio.to_thread(
                tools.mint_date_invite_via_bridge,
                req.instagram_username,
                req.suggested_activity or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/compare-lora")
    async def compare_lora_endpoint(req: CompareLoraRequest, request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "compare_lora", friendly_label="LoRA comparisons"
        )
        prompt_text = (req.prompt or "").strip()[:240]
        if not prompt_text:
            raise HTTPException(status_code=400, detail="Enter a prompt to compare.")
        t0 = time.perf_counter()
        result = await asyncio.to_thread(engine.generate_comparison, prompt_text)
        client_ip = telemetry.get_client_ip(request)
        country, city = telemetry.get_client_geo(request)
        await asyncio.to_thread(
            telemetry.log_chat_event,
            user_message=prompt_text,
            assistant_reply=json.dumps(
                {"base": result.get("base_reply", ""), "lora": result.get("lora_reply", "")},
                ensure_ascii=False,
            ),
            endpoint="compare_lora",
            session_id=req.session_id,
            client_ip=client_ip,
            country=country,
            city=city,
            mode=engine.mode,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        return result

    @app.post("/api/ping-sahil")
    async def ping_sahil_endpoint(req: PingSahilRequest, request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "ping_sahil", friendly_label="pings"
        )
        summary = ""
        if req.include_chat_summary and req.history:
            snippet_lines = []
            for m in req.history[-6:]:
                who = "Visitor" if m.role == "user" else "Clone"
                cleaned = re.sub(r"\[\d+\]\s*", "", m.content).replace("\n", " / ").strip()
                if cleaned:
                    snippet_lines.append(f"{who}: {cleaned[:110]}")
            summary = "\n".join(snippet_lines)
        try:
            return await asyncio.to_thread(
                guestbook.send_ping,
                req.name,
                req.contact,
                req.message,
                req.reason,
                summary,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/turing/round")
    async def turing_round_endpoint(req: TuringRoundRequest, request: Request) -> dict[str, Any]:
        await asyncio.to_thread(
            telemetry.enforce_rate_limit, request, "turing_round", friendly_label="Turing Test rounds"
        )
        rounds = tools.load_turing_rounds()
        if not rounds:
            raise HTTPException(status_code=404, detail="No curated Turing Test rounds found.")
        seen = set(req.seen_ids or [])
        pool = [r for r in rounds if r.get("id") not in seen] or rounds
        chosen = random.choice(pool)
        context_turns = chosen.get("context_turns") or [
            {"role": "user", "bubbles": [str(b) for b in chosen.get("prompt_bubbles", [])]}
        ]
        real_reply = str(chosen["real_reply"]).strip()
        t0 = time.perf_counter()
        clone_reply = await asyncio.to_thread(engine.generate_turing_clone, context_turns)
        client_ip = telemetry.get_client_ip(request)
        country, city = telemetry.get_client_geo(request)
        await asyncio.to_thread(
            telemetry.log_chat_event,
            user_message=f"[{chosen.get('tag', 'DM')}] {chosen.get('id', '')}",
            assistant_reply=clone_reply,
            endpoint="turing_round",
            session_id=req.session_id,
            client_ip=client_ip,
            country=country,
            city=city,
            mode=engine.mode,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        real_is_a = random.choice([True, False])
        return {
            "round_id": chosen.get("id", ""),
            "tag": chosen.get("tag", "DM"),
            "context_turns": context_turns,
            "option_a": real_reply if real_is_a else clone_reply,
            "option_b": clone_reply if real_is_a else real_reply,
            "real_choice": "a" if real_is_a else "b",
            "total_pool": len(rounds),
        }

    @app.get("/api/admin/logs")
    async def get_admin_chat_logs(
        request: Request,
        limit: int = 50,
        offset: int = 0,
        endpoint: str | None = None,
        session_id: str | None = None,
        secret: str | None = None,
    ) -> dict[str, Any]:
        expected = (os.environ.get("ADMIN_LOGS_SECRET") or "").strip()
        if not expected:
            raise HTTPException(status_code=404, detail="Not found.")
        auth_header = (request.headers.get("authorization") or "").strip()
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        provided = bearer or (secret or "").strip()
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Unauthorized.")
        logs = await asyncio.to_thread(
            telemetry.list_chat_logs,
            limit=limit,
            offset=offset,
            endpoint=endpoint,
            session_id=session_id,
        )
        return {"count": len(logs), "logs": logs}

    @app.post("/api/chat")
    async def chat_endpoint(req: ChatRequest, request: Request) -> StreamingResponse:
        raw_bubbles: list[str] = []
        if req.bubbles:
            raw_bubbles = [b.strip() for b in req.bubbles if b and b.strip()]
        elif req.message:
            raw_bubbles = [line.strip() for line in req.message.split("\n") if line.strip()]

        if not raw_bubbles:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        is_instant_card = (
            req.skip_voice
            or (
                req.premade_tool in _INTERACTIVE_WAIT_TOOLS
                and not (req.premade_tool == "create_date_invite" and (req.premade_args or {}).get("instagram_username"))
            )
        )
        await asyncio.to_thread(
            telemetry.enforce_rate_limit,
            request,
            "chat_card" if is_instant_card else "chat",
            friendly_label="messages",
        )

        client_ip = telemetry.get_client_ip(request)
        country, city = telemetry.get_client_geo(request)
        history_dicts = [{"role": m.role, "content": m.content} for m in req.history]
        formatted_user = format_user_bubbles(raw_bubbles)
        joined_user_text = "\n".join(raw_bubbles)
        turn_t0 = time.perf_counter()

        async def event_stream() -> AsyncGenerator[str, None]:
            executed_names: list[str] = []
            logged_reactions: list[str] = []
            try:
                tool_calls: list[dict[str, Any]] = []
                router_reaction: dict[str, Any] | None = None
                stage1_t0 = time.perf_counter()

                # ---- STAGE 1: Tool & Reaction Router (or direct premade_tool / card-event bypass) ----
                if req.skip_router:
                    tool_calls = []
                elif req.premade_tool and req.premade_tool in tools.TOOL_REGISTRY:
                    premade_args = req.premade_args or {}
                    if req.premade_tool == "get_vibe":
                        sec = tools.normalize_vibe_section(premade_args.get("section"))
                        status_msg = tools.VIBE_SECTION_STATUS.get(sec, "Pulling up interests & vibe...")
                    else:
                        status_msg = tools.TOOL_STATUS_MESSAGES.get(
                            req.premade_tool, f"Running {req.premade_tool}..."
                        )
                    yield sse_event("status", {"text": status_msg})
                    tool_calls = [{"name": req.premade_tool, "args": premade_args}]
                else:
                    yield sse_event("status", {"text": "Reading..."})
                    tool_calls, router_reaction = await asyncio.to_thread(
                        engine.route_tools, formatted_user, history_dicts, len(raw_bubbles)
                    )
                stage1_ms = int((time.perf_counter() - stage1_t0) * 1000)

                emitted_react_bubbles: set[int] = set()
                if router_reaction:
                    emitted_react_bubbles.add(router_reaction["bubble_index"])
                    if router_reaction.get("emoji"):
                        logged_reactions.append(str(router_reaction["emoji"]))
                    yield sse_event("reaction", router_reaction)

                context_chunks: list[str] = []
                executed_labels: list[str] = []
                shown_set = {s.strip().lower() for s in req.shown_cards if s and s.strip()}
                explicit_reshow = bool(req.premade_tool) or bool(_RE_RESHOW.search(joined_user_text))
                emitted_any_card = False

                _CARD_LABELS = {
                    "bio": "About Sahil / Bio",
                    "projects": "Projects",
                    "experience": "Work & Tech Stack",
                    "photos": "Photo Gallery",
                    "contact": "Contact & Links",
                    "date_invite": "date.sahil.gg Date Pass",
                    "xray": "2-Stage LoRA X-Ray",
                    "guestbook": "Sahil's Guestbook",
                    "lora_diff": "Base vs. Sahil LoRA Split",
                    "ping_sahil": "Ping Real Sahil",
                    "turing_test": "Mini Turing Test",
                }

                for call in tool_calls:
                    t_name = call["name"]
                    t_args = call.get("args") or {}
                    result = tools.execute_tool(t_name, t_args)
                    if result:
                        if result["card_type"] == "xray":
                            result["data"]["stage1"]["latency_ms"] = stage1_ms
                            result["data"]["stage1"]["model"] = getattr(engine, "model_id", DEFAULT_MODEL_ID)
                            result["data"]["stage1"]["mode"] = engine.mode
                            result["data"]["stage1"]["raw_json"] = {
                                "tools": tool_calls,
                                "reaction": router_reaction,
                            }

                        card_key = make_card_key(result["card_type"], result["data"])
                        should_emit_card = (
                            result["card_type"] in _ALWAYS_EMIT_CARD_TYPES
                            or explicit_reshow
                            or not card_already_shown(card_key, shown_set)
                        )

                        executed_names.append(t_name)
                        if result["card_type"] == "vibe":
                            executed_labels.append(result["data"].get("section_title") or "Vibe & Interests")
                        else:
                            executed_labels.append(_CARD_LABELS.get(result["card_type"], result["card_type"]))
                        # ALWAYS keep facts in <context> so follow-up turns stay grounded!
                        context_chunks.append(result["context_text"])

                        if should_emit_card:
                            if not req.premade_tool:
                                if t_name == "get_vibe":
                                    sec = tools.normalize_vibe_section(t_args.get("section"))
                                    status_txt = tools.VIBE_SECTION_STATUS.get(sec, "Pulling up interests & vibe...")
                                else:
                                    status_txt = tools.TOOL_STATUS_MESSAGES.get(t_name, f"Pulling up {t_name}...")
                                yield sse_event("status", {"text": status_txt})
                            shown_set.add(card_key)
                            emitted_any_card = True
                            yield sse_event(
                                "tool_card",
                                {
                                    "card_type": result["card_type"],
                                    "card_key": card_key,
                                    "data": result["data"],
                                },
                            )

                # If the visitor opened an interactive card via a deterministic button, show the card
                # immediately and wait for them to complete it instead of firing Stage 2 prematurely.
                if is_instant_card and emitted_any_card:
                    yield sse_event(
                        "done",
                        {
                            "raw_reply": "",
                            "user_turn_content": formatted_user,
                            "skipped_voice": True,
                        },
                    )
                    return

                # ---- STAGE 2: Live Token-Streaming Voice LoRA ----
                yield sse_event("status", {"text": "Typing..."})
                if req.card_event_context and req.card_event_context.strip():
                    context_chunks.insert(0, req.card_event_context.strip())
                combined_context = "\n\n".join(context_chunks) if context_chunks else None

                loop = asyncio.get_running_loop()
                token_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                def _producer() -> None:
                    try:
                        for chunk in engine.stream_voice(
                            raw_bubbles,
                            history_dicts,
                            combined_context,
                            executed_names,
                            executed_labels,
                            cards_just_shown=emitted_any_card,
                        ):
                            loop.call_soon_threadsafe(token_queue.put_nowait, ("token", chunk))
                        loop.call_soon_threadsafe(token_queue.put_nowait, ("end", None))
                    except BaseException as exc:
                        loop.call_soon_threadsafe(token_queue.put_nowait, ("error", exc))

                threading.Thread(target=_producer, daemon=True).start()

                full_chunks: list[str] = []
                line_buf = ""
                in_header = True
                emitted_bubbles = 0

                def _classify_line(raw_line: str) -> tuple[str, dict[str, Any]] | None:
                    nonlocal in_header, emitted_bubbles
                    cleaned = raw_line.strip()
                    if not cleaned:
                        return None
                    if in_header:
                        match = RE_REACT_LINE.match(cleaned)
                        if match:
                            idx = max(1, int(match.group(1)))
                            emoji = match.group(2).strip()
                            if emoji and idx not in emitted_react_bubbles:
                                emitted_react_bubbles.add(idx)
                                logged_reactions.append(emoji)
                                return ("reaction", {"bubble_index": idx, "emoji": emoji})
                            return None
                        in_header = False
                    emitted_bubbles += 1
                    return ("bubble", {"text": cleaned})

                while True:
                    kind, payload = await token_queue.get()
                    if kind == "error":
                        raise payload
                    if kind == "end":
                        break

                    chunk = str(payload)
                    full_chunks.append(chunk)
                    yield sse_event("token", {"text": chunk})

                    line_buf += chunk
                    while "\n" in line_buf:
                        completed_line, line_buf = line_buf.split("\n", 1)
                        ev = _classify_line(completed_line)
                        if ev:
                            yield sse_event(ev[0], ev[1])

                # Flush any final trailing line after stream finishes
                if line_buf.strip():
                    ev = _classify_line(line_buf)
                    if ev:
                        yield sse_event(ev[0], ev[1])

                raw_reply = "".join(full_chunks).strip()
                if emitted_bubbles == 0 and raw_reply:
                    # Fallback if reply somehow had only a reaction line or whitespace edge case
                    _, fallback_bubbles = parse_reply(raw_reply)
                    for b in fallback_bubbles:
                        yield sse_event("bubble", {"text": b})

                await asyncio.to_thread(
                    telemetry.log_chat_event,
                    user_message=joined_user_text,
                    assistant_reply=raw_reply,
                    endpoint="chat",
                    session_id=req.session_id,
                    client_ip=client_ip,
                    country=country,
                    city=city,
                    tools_used=executed_names,
                    reaction=" ".join(logged_reactions),
                    mode=engine.mode,
                    latency_ms=int((time.perf_counter() - turn_t0) * 1000),
                )

                yield sse_event(
                    "done",
                    {
                        "raw_reply": raw_reply,
                        "user_turn_content": formatted_user,
                    },
                )
            except Exception as exc:
                await asyncio.to_thread(
                    telemetry.log_chat_event,
                    user_message=joined_user_text,
                    assistant_reply="",
                    endpoint="chat",
                    session_id=req.session_id,
                    client_ip=client_ip,
                    country=country,
                    city=city,
                    tools_used=executed_names,
                    reaction=" ".join(logged_reactions),
                    mode=engine.mode,
                    latency_ms=int((time.perf_counter() - turn_t0) * 1000),
                    error=str(exc),
                )
                yield sse_event("error", {"message": str(exc)})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sahil's 2-Stage Generative UI Portfolio Server.")
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER_PATH,
        help="Path to the trained QLoRA adapter directory.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Base model ID override (auto-detected from adapter_config.json; fallback: google/gemma-4-12B-it).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=os.environ.get("MOCK_MODE", "").lower() in {"1", "true", "yes"},
        help="Run in fast mock mode without loading a GPU model.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(mock=args.mock, model_id=args.model_id, adapter_path=args.adapter)
    active_model = getattr(app.state.engine, "model_id", args.model_id or DEFAULT_MODEL_ID)
    mode_label = "MOCK MODE (no GPU)" if args.mock else f"GPU 2-STAGE MODE ({active_model})"
    print(f"\n  Sahil Clone Portfolio -> http://{args.host}:{args.port}  [{mode_label}]\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
