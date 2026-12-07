"""
v2 Dataset Cleanup — Step 3: Build cleaned v2 Instagram + grounded portfolio JSONL datasets.

Combines:
1. Cleaned 2024+ Instagram DMs (exact Step 2 pipeline: mojibake fix, edited-message
   reconciliation, system/doodle/nickname filtering, `[1]`/`[2]` bubble numbering,
   `[react <n>: <emoji>]`, PII scrubbing, max_turn_chars=1500, 20% thread cap),
   EXCLUDING threads marked `exclude=yes` in `dataset_v2/flagged_threads_report.csv`.
2. Grounded portfolio conversations from `dataset_v2/grounded_portfolio.jsonl`,
   stratified 90/10 into train/eval by category, with configurable train upsampling
   (`--grounded-repeat 2`, targeting ~7-9% of total training sessions).

Outputs (all in `project_hmm/dataset_v2/`):
    - train_v2.jsonl
    - eval_v2.jsonl
    - spot_check_v2.txt   (20 random Instagram sessions + 15 random grounded sessions)
    - dataset_v2_stats.json

Runs strict schema + reaction-index bounds validation on BOTH output JSONL files (0 errors!).

Usage:
    python project_hmm/v2_data/build_v2_dataset.py
    python project_hmm/v2_data/build_v2_dataset.py --grounded-repeat 2 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Any

# Allow importing ig_utils from project_hmm/
PROJECT_HMM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_HMM_DIR not in sys.path:
    sys.path.insert(0, PROJECT_HMM_DIR)

from ig_utils import load_thread  # noqa: E402

DEFAULT_EXPORT_ROOT = os.path.abspath(os.path.join(PROJECT_HMM_DIR, ".."))
DEFAULT_MY_NAME = "Sahil Manchanda v2.3"
DEFAULT_CSV = os.path.join(PROJECT_HMM_DIR, "threads_summary.csv")
DEFAULT_OUT_DIR = os.path.join(PROJECT_HMM_DIR, "dataset_v2")
DEFAULT_FLAGGED_CSV = os.path.join(DEFAULT_OUT_DIR, "flagged_threads_report.csv")
DEFAULT_GROUNDED_JSONL = os.path.join(DEFAULT_OUT_DIR, "grounded_portfolio.jsonl")

# EXACT shared system prompt contract (must match webapp Stage 2 character-for-character!)
CASUAL_SYSTEM_PROMPT = (
    "You are Sahil. Reply naturally in your own texting style. "
    "Separate rapid back-to-back messages with newlines. "
    "User messages are numbered [1], [2], etc. "
    "When a message warrants a reaction, start your reply with [react <n>: <emoji>] on its own line."
)

GROUNDED_SYSTEM_PROMPT_PREFIX = (
    f"{CASUAL_SYSTEM_PROMPT}\n\n"
    "Use ONLY the facts inside <context> below when talking about your bio, projects, work experience, "
    "photos, likes, or contact info. Never invent companies, projects, hobbies, or personal details "
    "not listed there. The UI is already showing cards for this info, so react and talk about it "
    "naturally without repeating every bullet word-for-word.\n"
    "<context>\n"
)

RE_REACT_LINE = re.compile(r"^\[react\s+(\d+):\s*(.+?)\]$")
RE_USER_BUBBLE = re.compile(r"^\[(\d+)\]\s+.+$")

FILLER_WORDS = {
    "ok", "okay", "okk", "okkk", "kk", "k", "yes", "yeah", "yea", "yep", "yup",
    "no", "nah", "nope", "haan", "han", "ha", "hm", "hmm", "hmmm", "hmmmm",
    "lol", "lmao", "lmaoo", "haha", "hahaha", "hahahaha", "hehe",
    "nice", "cool", "true", "same", "fr", "real", "oh", "ohh", "ohhh",
    "acha", "accha", "okie", "oky", "ty", "thanks", "thank you", "thx",
    "hbd", "happy birthday", "happy birthday!", "gm", "gn", "bro", "bruh",
}

# --- PII scrubbing regexes (exact match to Step 2) ---
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_UPI = re.compile(
    r"\b[A-Za-z0-9._-]{2,}@(?:ok(?:axis|hdfcbank|icici|sbi)|ybl|ibl|axl|paytm|upi|apl|fbl|jupiteraxis|icici|sbi|hdfcbank)\b",
    re.IGNORECASE,
)
RE_PHONE = re.compile(
    r"(?<!\w)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)"
    r"|(?<!\w)\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}(?!\w)"
)
RE_OTP = re.compile(
    r"\b((?:otp|code|pin|password|passcode|verification)\s*(?:is|:|=|-)?\s*)(\d{4,8})\b",
    re.IGNORECASE,
)
RE_ALNUM = re.compile(r"[A-Za-z0-9]")

# --- Invisible media / attachment break & secondary deictic guard regexes ---
RE_SYSTEM_MEDIA_BREAK = re.compile(
    r"\b(?:attachment|sticker|reel|post|story|doodle|voice message)\b|update your app to view",
    re.IGNORECASE,
)
RE_DEICTIC_MEDIA = re.compile(
    r"\b(?:seen this|watch this|look at this|check this out|either of these|"
    r"both of these|which of these|any of these|one of these|do you like this|"
    r"do u like this|this reel|this vid|this video|this pic|this photo|"
    r"this meme|ye dekh)\b",
    re.IGNORECASE,
)
RE_EXPLICIT_INVISIBLE_MEDIA = re.compile(
    r"\b(?:this reel|this vid|this video|this pic|this photo|this meme|ye dekh)\b",
    re.IGNORECASE,
)
RE_EXPLICIT_TOPIC_CUES = re.compile(
    r"\b(?:movie|movies|show|shows|series|anime|episode|season|game|games|song|songs|"
    r"album|book|books|project|app|site|website|code|trailer|youtube|netflix|spotify|"
    r"gta|valorant|genshin|uncharted|stranger things|community|office|kpop|bts)\b",
    re.IGNORECASE,
)
RE_BUBBLE_NUM_PREFIX = re.compile(r"^\[\d+\]\s*", re.MULTILINE)


def get_media_break_reason(msg: dict[str, Any]) -> str | None:
    """Return a break reason if a message represents an invisible attachment/media/pure link."""
    if msg.get("has_share"):
        return "has_share"
    if msg.get("has_media"):
        return "has_media"
    content = msg.get("content", "")
    if msg.get("is_system"):
        if RE_SYSTEM_MEDIA_BREAK.search(content):
            return "system_media"
        return None
    if RE_URL.search(content):
        without_urls = RE_URL.sub("", content)
        if not RE_ALNUM.search(without_urls):
            return "pure_link"
    return None


def has_orphaned_deictic_reference(chunk: list[dict[str, str]]) -> bool:
    """Secondary deictic guard: detect assistant turns referencing invisible media/attachments."""
    prior_user_text_parts: list[str] = []
    for i in range(0, len(chunk) - 1, 2):
        u_raw = chunk[i]["content"]
        a_raw = chunk[i + 1]["content"]
        u_plain = RE_BUBBLE_NUM_PREFIX.sub("", u_raw).replace("\n", " ").strip()
        a_flat = strip_react_prefix(a_raw).replace("\n", " ").strip()

        if RE_DEICTIC_MEDIA.search(a_flat):
            # Immediately after a [link]-containing user message -> always drop
            if "[link]" in u_plain:
                return True
            # First assistant turn in chunk without a concrete topic/show/game/project in user turn
            if i == 0:
                u_words = u_plain.split()
                has_explicit_topic = bool(RE_EXPLICIT_TOPIC_CUES.search(u_plain)) or (
                    " or " in f" {u_plain.lower()} " and len(u_words) >= 6
                )
                if not has_explicit_topic:
                    return True
            # Later turn with explicit invisible-media phrase ("this reel", "this pic", "ye dekh", etc.)
            elif RE_EXPLICIT_INVISIBLE_MEDIA.search(a_flat):
                all_prior = " ".join(prior_user_text_parts + [u_plain])
                if not RE_EXPLICIT_TOPIC_CUES.search(all_prior):
                    return True

        prior_user_text_parts.append(u_plain)
    return False


def scrub_pii(text: str, stats: Counter[str]) -> str:
    text, n = RE_URL.subn("[link]", text)
    stats["urls"] += n
    text, n = RE_EMAIL.subn("[email]", text)
    stats["emails"] += n
    text, n = RE_UPI.subn("[upi]", text)
    stats["upi_ids"] += n
    text, n = RE_PHONE.subn("[phone]", text)
    stats["phones"] += n
    text, n = RE_OTP.subn(r"\1[code]", text)
    stats["otps"] += n
    return text


def clean_bubble(text: str, pii_stats: Counter[str]) -> str:
    t = re.sub(r"\s*\r?\n\s*", " ", text.strip())
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = scrub_pii(t, pii_stats)
    return t.strip()


def strip_react_prefix(turn_text: str) -> str:
    lines = turn_text.split("\n")
    idx = 0
    while idx < len(lines) and RE_REACT_LINE.match(lines[idx].strip()):
        idx += 1
    return "\n".join(lines[idx:])


def is_pure_filler_turn(turn_text: str) -> bool:
    text_only = strip_react_prefix(turn_text)
    lines = [ln.strip().lower() for ln in text_only.split("\n") if ln.strip()]
    if not lines:
        return True
    for ln in lines:
        stripped_punct = re.sub(r"[^\w\s]", "", ln).strip()
        if not stripped_punct:
            continue
        if stripped_punct not in FILLER_WORDS:
            return False
    return True


def sessionize_messages(
    msgs: list[dict[str, Any]],
    gap_ms: int,
    media_break_stats: Counter[str],
) -> list[list[dict[str, Any]]]:
    """Split chronological messages into coherent text-only sessions.

    Inserts a HARD SESSION BREAK whenever a message contains an invisible attachment,
    shared reel/post, photo/video/audio/gif, media system placeholder, or pure URL `[link]`.
    Non-media system events (e.g. 'Liked a message') are skipped without breaking text flow.
    """
    if not msgs:
        return []
    sessions: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    last_ts: int | None = None

    for m in msgs:
        break_reason = get_media_break_reason(m)
        if break_reason is not None:
            media_break_stats["total_media_events"] += 1
            media_break_stats[break_reason] += 1
            if current:
                sessions.append(current)
                current = []
                last_ts = None
                media_break_stats["sessions_split"] += 1
            continue

        if m["is_system"]:
            # Non-media system event (reaction notification, theme change, etc.) -> ignore
            continue

        if current and last_ts is not None and (m["timestamp_ms"] - last_ts > gap_ms):
            sessions.append(current)
            current = [m]
        else:
            current.append(m)
        last_ts = m["timestamp_ms"]

    if current:
        sessions.append(current)
    return sessions


def build_turns(
    session_msgs: list[dict[str, Any]],
    my_name: str,
    pii_stats: Counter[str],
    include_reactions: bool = True,
) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    cur_role: str | None = None
    cur_bubbles: list[str] = []
    pending_reactions: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal cur_role, cur_bubbles, pending_reactions
        if cur_role and cur_bubbles:
            if cur_role == "user":
                numbered = [f"[{idx}] {text}" for idx, text in enumerate(cur_bubbles, 1)]
                content = "\n".join(numbered)
            elif include_reactions and pending_reactions:
                react_lines = [f"[react {idx}: {emoji}]" for idx, emoji in pending_reactions]
                content = "\n".join(react_lines + cur_bubbles)
                pending_reactions = []
            else:
                content = "\n".join(cur_bubbles)
            turns.append({"role": cur_role, "content": content})
        cur_role = None
        cur_bubbles = []

    for m in session_msgs:
        role = "assistant" if m["sender_name"] == my_name else "user"
        bubble = clean_bubble(m["content"], pii_stats)
        if not bubble:
            continue
        if role != cur_role:
            flush()
            cur_role = role
            if role == "user":
                pending_reactions = []
        cur_bubbles.append(bubble)

        if role == "user" and include_reactions:
            bubble_idx = len(cur_bubbles)
            for r in m.get("reactions", []):
                if r.get("actor") == my_name and r.get("reaction"):
                    pending_reactions.append((bubble_idx, r["reaction"]))
                    break
    flush()

    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()

    return turns


def chunk_turns(
    turns: list[dict[str, str]],
    max_turns: int,
    max_chars: int,
    max_turn_chars: int,
    drop_stats: Counter[str],
) -> list[list[dict[str, str]]]:
    if not turns:
        return []
    chunks: list[list[dict[str, str]]] = []
    cur: list[dict[str, str]] = []
    cur_chars = 0

    for i in range(0, len(turns) - 1, 2):
        u_turn, a_turn = turns[i], turns[i + 1]
        pair_chars = len(u_turn["content"]) + len(a_turn["content"])

        if (
            len(u_turn["content"]) > max_turn_chars
            or len(a_turn["content"]) > max_turn_chars
            or pair_chars > max_chars
        ):
            if cur:
                chunks.append(cur)
                cur = []
                cur_chars = 0
            drop_stats["oversized_turn"] += 1
            continue

        if cur and (len(cur) + 2 > max_turns or cur_chars + pair_chars > max_chars):
            chunks.append(cur)
            cur = []
            cur_chars = 0

        cur.extend([u_turn, a_turn])
        cur_chars += pair_chars

    if cur:
        chunks.append(cur)
    return chunks


def cap_dominant_threads(
    by_thread: dict[str, list[dict[str, Any]]],
    max_share: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    working = {k: list(v) for k, v in by_thread.items() if v}
    before_counts = {k: len(v) for k, v in working.items()}

    if max_share < 1.0 and len(working) > 1:
        for _ in range(10):
            total = sum(len(v) for v in working.values())
            if total == 0:
                break
            changed = False
            for folder, items in list(working.items()):
                other_total = total - len(items)
                allowed = max(1, int(other_total * (max_share / (1.0 - max_share))))
                if len(items) > allowed:
                    working[folder] = rng.sample(items, allowed)
                    changed = True
            if not changed:
                break

    capped_info = {
        k: (before_counts[k], len(working[k]))
        for k in working
        if len(working[k]) < before_counts[k]
    }
    combined = [ex for items in working.values() for ex in items]
    return combined, capped_info


def estimate_tokens(messages: list[dict[str, str]]) -> int:
    return sum(max(1, len(m["content"]) // 4) + 6 for m in messages)


def stratified_split_grounded(
    items: list[dict[str, Any]],
    eval_ratio: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split grounded examples into (train, eval) stratified by category."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_cat[item.get("category", "other")].append(item)

    train_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        cat_items = list(by_cat[cat])
        rng.shuffle(cat_items)
        n_eval = max(1, int(round(len(cat_items) * eval_ratio))) if len(cat_items) >= 2 else 0
        eval_out.extend(cat_items[:n_eval])
        train_out.extend(cat_items[n_eval:])

    return train_out, eval_out


def validate_jsonl_file(path: str) -> dict[str, Any]:
    """Strictly validate schema, system prompt contract, bubble numbering, and reaction index bounds."""
    errors: list[str] = []
    total = 0
    casual_count = 0
    grounded_count = 0
    total_reactions = 0
    react_turns = 0
    my_turns = 0
    my_bubbles = 0
    reaction_emojis: Counter[str] = Counter()

    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: invalid JSON ({exc})")
                continue

            if set(obj.keys()) != {"messages"} or not isinstance(obj["messages"], list):
                errors.append(f"Line {line_no}: expected dict with only key 'messages'")
                continue

            msgs = obj["messages"]
            if len(msgs) < 3:
                errors.append(f"Line {line_no}: fewer than 3 messages")
                continue

            sys_msg = msgs[0]
            if sys_msg.get("role") != "system" or not isinstance(sys_msg.get("content"), str):
                errors.append(f"Line {line_no}: invalid system message")
                continue

            sc = sys_msg["content"]
            if sc == CASUAL_SYSTEM_PROMPT:
                casual_count += 1
            elif sc.startswith(GROUNDED_SYSTEM_PROMPT_PREFIX) and sc.endswith("\n</context>"):
                grounded_count += 1
            else:
                errors.append(f"Line {line_no}: system prompt does not match exact casual or grounded contract")

            turns = msgs[1:]
            if len(turns) % 2 != 0:
                errors.append(f"Line {line_no}: non-even turn count ({len(turns)})")
                continue

            for t_idx in range(0, len(turns), 2):
                u = turns[t_idx]
                a = turns[t_idx + 1]
                if u.get("role") != "user" or a.get("role") != "assistant":
                    errors.append(f"Line {line_no}, turn {t_idx}: expected user->assistant roles")
                    continue

                u_lines = [ln for ln in u["content"].split("\n") if ln.strip()]
                if not u_lines:
                    errors.append(f"Line {line_no}, turn {t_idx}: empty user content")
                    continue

                for expected_n, uln in enumerate(u_lines, 1):
                    um = RE_USER_BUBBLE.match(uln)
                    if not um or int(um.group(1)) != expected_n:
                        errors.append(
                            f"Line {line_no}, turn {t_idx}: expected bubble [{expected_n}] numbering"
                        )
                        break
                max_u = len(u_lines)

                my_turns += 1
                a_lines = [ln for ln in a["content"].split("\n") if ln.strip()]
                if not a_lines:
                    errors.append(f"Line {line_no}, turn {t_idx}: empty assistant content")
                    continue

                in_rxn_header = True
                turn_has_rxn = False
                text_lines = 0
                for aln in a_lines:
                    rm = RE_REACT_LINE.match(aln.strip())
                    if rm:
                        if not in_rxn_header:
                            errors.append(
                                f"Line {line_no}, turn {t_idx}: [react] appeared after text bubble"
                            )
                        target_idx = int(rm.group(1))
                        emoji = rm.group(2).strip()
                        if target_idx < 1 or target_idx > max_u:
                            errors.append(
                                f"Line {line_no}, turn {t_idx}: react index {target_idx} out of bounds [1..{max_u}]"
                            )
                        if not emoji:
                            errors.append(f"Line {line_no}, turn {t_idx}: empty reaction emoji")
                        total_reactions += 1
                        reaction_emojis[emoji] += 1
                        turn_has_rxn = True
                    else:
                        in_rxn_header = False
                        text_lines += 1

                if text_lines == 0:
                    errors.append(f"Line {line_no}, turn {t_idx}: assistant turn has zero non-reaction bubbles")
                my_bubbles += text_lines
                if turn_has_rxn:
                    react_turns += 1

    return {
        "file": path,
        "total_examples": total,
        "casual_examples": casual_count,
        "grounded_examples": grounded_count,
        "my_turns": my_turns,
        "my_bubbles": my_bubbles,
        "react_turns": react_turns,
        "total_reactions": total_reactions,
        "top_reactions": dict(reaction_emojis.most_common(12)),
        "error_count": len(errors),
        "sample_errors": errors[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v2 cleaned Instagram + grounded portfolio datasets.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT)
    parser.add_argument("--my-name", default=DEFAULT_MY_NAME)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--flagged-csv", default=DEFAULT_FLAGGED_CSV)
    parser.add_argument("--grounded-jsonl", default=DEFAULT_GROUNDED_JSONL)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--since", default="2024-01-01")
    parser.add_argument("--session-gap-mins", type=int, default=180)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-chars", type=int, default=3200)
    parser.add_argument("--max-turn-chars", type=int, default=1500)
    parser.add_argument("--min-my-chars", type=int, default=20)
    parser.add_argument("--min-their-msgs", type=int, default=5)
    parser.add_argument("--max-thread-share", type=float, default=0.20)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--grounded-eval-ratio", type=float, default=0.10)
    parser.add_argument("--grounded-repeat", type=int, default=2, help="Upsample factor for grounded train set.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    inbox_dir = os.path.join(args.export_root, "your_instagram_activity", "messages", "inbox")
    since_ts_ms = int(dt.datetime.strptime(args.since, "%Y-%m-%d").timestamp() * 1000)
    gap_ms = args.session_gap_mins * 60 * 1000

    # Load excluded threads from flagged_threads_report.csv
    excluded_folders: set[str] = set()
    if os.path.isfile(args.flagged_csv):
        with open(args.flagged_csv, "r", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get("exclude", "").strip().lower() == "yes":
                    excluded_folders.add(r["thread_folder"].strip())

    # Load threads_summary.csv
    with open(args.csv, "r", encoding="utf-8-sig") as fh:
        csv_rows = list(csv.DictReader(fh))

    all_included_rows = [
        r for r in csv_rows
        if r["include"].strip().lower() == "yes"
        and int(r.get("their_clean_msgs", 0)) >= args.min_their_msgs
    ]
    kept_rows = [r for r in all_included_rows if r["thread_folder"].strip() not in excluded_folders]
    actually_excluded_count = len(all_included_rows) - len(kept_rows)

    pii_stats: Counter[str] = Counter()
    drop_stats: Counter[str] = Counter()
    media_break_stats: Counter[str] = Counter()
    by_thread: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_sessions_total = 0
    total_edits_merged = 0

    for row in kept_rows:
        folder = row["thread_folder"]
        tdir = os.path.join(inbox_dir, folder)
        if not os.path.isdir(tdir):
            continue

        thread = load_thread(tdir)
        total_edits_merged += thread.get("edits_merged", 0)
        # Keep ALL chronologically sorted 2024+ messages (including shares/media/system attachments)
        # so sessionize_messages() can insert hard session breaks at invisible attachments!
        msgs_2024 = [m for m in thread["messages"] if m["timestamp_ms"] >= since_ts_ms]
        if not msgs_2024:
            continue

        sessions = sessionize_messages(msgs_2024, gap_ms, media_break_stats)
        raw_sessions_total += len(sessions)

        for sess in sessions:
            turns = build_turns(sess, args.my_name, pii_stats)
            if len(turns) < 2:
                drop_stats["one_sided_session"] += 1
                continue

            for chunk in chunk_turns(turns, args.max_turns, args.max_chars, args.max_turn_chars, drop_stats):
                my_turns = [t["content"] for t in chunk if t["role"] == "assistant"]
                my_text_only = [strip_react_prefix(x) for x in my_turns]
                my_chars = sum(len(x.replace("\n", "").strip()) for x in my_text_only)
                if my_chars < args.min_my_chars:
                    drop_stats["too_short"] += 1
                    continue
                if all(is_pure_filler_turn(x) for x in my_turns):
                    drop_stats["filler_only"] += 1
                    continue
                if not any(RE_ALNUM.search(re.sub(r"\[(link|email|upi|phone|code)\]", "", x)) for x in my_text_only):
                    drop_stats["placeholder_only"] += 1
                    continue
                if has_orphaned_deictic_reference(chunk):
                    drop_stats["orphaned_deictic"] += 1
                    continue

                messages = [{"role": "system", "content": CASUAL_SYSTEM_PROMPT}, *chunk]
                by_thread[folder].append(
                    {
                        "source": "instagram",
                        "thread_folder": folder,
                        "messages": messages,
                    }
                )

    pre_cap_casual = sum(len(v) for v in by_thread.values())
    casual_examples, capped_info = cap_dominant_threads(by_thread, args.max_thread_share, rng)
    rng.shuffle(casual_examples)

    casual_eval_n = max(1, int(round(len(casual_examples) * args.eval_ratio))) if casual_examples else 0
    casual_eval = casual_examples[:casual_eval_n]
    casual_train = casual_examples[casual_eval_n:]

    # Load grounded portfolio examples & stratified 90/10 split
    grounded_all: list[dict[str, Any]] = []
    with open(args.grounded_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                rec["source"] = "grounded_portfolio"
                grounded_all.append(rec)

    grounded_train_unique, grounded_eval = stratified_split_grounded(
        grounded_all, args.grounded_eval_ratio, rng
    )
    grounded_train_upsampled: list[dict[str, Any]] = []
    for _ in range(max(1, args.grounded_repeat)):
        grounded_train_upsampled.extend(grounded_train_unique)

    # Combine & shuffle train / eval
    train_examples = list(casual_train) + list(grounded_train_upsampled)
    eval_examples = list(casual_eval) + list(grounded_eval)
    rng.shuffle(train_examples)
    rng.shuffle(eval_examples)

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train_v2.jsonl")
    eval_path = os.path.join(args.out_dir, "eval_v2.jsonl")
    spot_path = os.path.join(args.out_dir, "spot_check_v2.txt")
    stats_path = os.path.join(args.out_dir, "dataset_v2_stats.json")

    def write_jsonl(path: str, items: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps({"messages": item["messages"]}, ensure_ascii=False) + "\n")

    write_jsonl(train_path, train_examples)
    write_jsonl(eval_path, eval_examples)

    # Spot-check file: 20 random Instagram sessions + 15 random grounded portfolio sessions
    spot_ig = rng.sample(casual_train, min(20, len(casual_train)))
    spot_gp = rng.sample(grounded_train_unique, min(15, len(grounded_train_unique)))

    with open(spot_path, "w", encoding="utf-8") as fh:
        fh.write(
            f"=== v2 Spot-Check Sample ({len(spot_ig)} Instagram + {len(spot_gp)} Grounded Portfolio sessions) ===\n\n"
        )
        fh.write("==================== PART 1: INSTAGRAM CHAT SESSIONS ====================\n\n")
        for idx, ex in enumerate(spot_ig, 1):
            fh.write(f"--- IG Session #{idx} ({len(ex['messages']) - 1} turns) ---\n")
            for msg in ex["messages"]:
                if msg["role"] == "system":
                    continue
                prefix = "THEM" if msg["role"] == "user" else " YOU"
                indented = msg["content"].replace("\n", "\n      | ")
                fh.write(f"{prefix}: {indented}\n")
            fh.write("\n")

        fh.write("==================== PART 2: GROUNDED PORTFOLIO SESSIONS ====================\n\n")
        for idx, ex in enumerate(spot_gp, 1):
            cat = ex.get("category", "unknown")
            fh.write(f"--- Grounded Session #{idx} [category={cat}] ({len(ex['messages']) - 1} turns) ---\n")
            sys_txt = ex["messages"][0]["content"]
            ctx_part = sys_txt.split("<context>\n", 1)[-1].rsplit("\n</context>", 1)[0]
            ctx_preview = ctx_part.splitlines()[0] if ctx_part else ""
            fh.write(f" CTX: {ctx_preview} ({len(ctx_part)} chars)\n")
            for msg in ex["messages"][1:]:
                prefix = "USER" if msg["role"] == "user" else " YOU"
                indented = msg["content"].replace("\n", "\n      | ")
                fh.write(f"{prefix}: {indented}\n")
            fh.write("\n")

    # Strictly validate BOTH written JSONL files from disk!
    train_val = validate_jsonl_file(train_path)
    eval_val = validate_jsonl_file(eval_path)
    assert train_val["error_count"] == 0, f"train_v2.jsonl validation failed: {train_val['sample_errors']}"
    assert eval_val["error_count"] == 0, f"eval_v2.jsonl validation failed: {eval_val['sample_errors']}"

    # Token estimates & thread shares
    train_est_tokens = sum(estimate_tokens(ex["messages"]) for ex in train_examples)
    eval_est_tokens = sum(estimate_tokens(ex["messages"]) for ex in eval_examples)
    casual_train_tokens = sum(estimate_tokens(ex["messages"]) for ex in casual_train)
    grounded_train_tokens = sum(estimate_tokens(ex["messages"]) for ex in grounded_train_upsampled)
    max_seq_est = max(
        (estimate_tokens(ex["messages"]) for ex in train_examples + eval_examples),
        default=0,
    )

    thread_final_counts = Counter(ex["thread_folder"] for ex in casual_examples)
    top_shares = [
        round(cnt / max(1, len(casual_examples)) * 100, 1)
        for _, cnt in thread_final_counts.most_common(5)
    ]

    grounded_cat_train = Counter(ex.get("category", "other") for ex in grounded_train_unique)
    grounded_cat_eval = Counter(ex.get("category", "other") for ex in grounded_eval)

    grounded_train_share_pct = round(
        len(grounded_train_upsampled) / max(1, len(train_examples)) * 100, 2
    )

    summary = {
        "version": "v2",
        "target_model": "Qwen/Qwen3-8B",
        "chat_template_note": "Train and serve with enable_thinking=False",
        "config": {
            "since": args.since,
            "session_gap_mins": args.session_gap_mins,
            "max_turns": args.max_turns,
            "max_chars": args.max_chars,
            "max_turn_chars": args.max_turn_chars,
            "min_my_chars": args.min_my_chars,
            "min_their_msgs": args.min_their_msgs,
            "max_thread_share": args.max_thread_share,
            "eval_ratio": args.eval_ratio,
            "grounded_eval_ratio": args.grounded_eval_ratio,
            "grounded_repeat": args.grounded_repeat,
            "seed": args.seed,
        },
        "cleanup": {
            "csv_included_threads": len(all_included_rows),
            "opener_threads_excluded": actually_excluded_count,
            "threads_kept": len(kept_rows),
            "active_threads_in_dataset": len(thread_final_counts),
            "media_breaks": dict(media_break_stats),
            "orphaned_deictic_dropped": drop_stats.get("orphaned_deictic", 0),
        },
        "counts": {
            "raw_instagram_sessions": raw_sessions_total,
            "pre_cap_casual_examples": pre_cap_casual,
            "post_cap_casual_examples": len(casual_examples),
            "casual_train_examples": len(casual_train),
            "casual_eval_examples": len(casual_eval),
            "grounded_total_unique": len(grounded_all),
            "grounded_train_unique": len(grounded_train_unique),
            "grounded_train_upsampled": len(grounded_train_upsampled),
            "grounded_eval_examples": len(grounded_eval),
            "total_train_examples": len(train_examples),
            "total_eval_examples": len(eval_examples),
            "grounded_share_of_train_pct": grounded_train_share_pct,
            "train_my_turns": train_val["my_turns"],
            "train_my_bubbles": train_val["my_bubbles"],
            "avg_bubbles_per_my_turn": round(train_val["my_bubbles"] / max(1, train_val["my_turns"]), 2),
            "train_turns_with_reaction": train_val["react_turns"],
            "train_total_reactions": train_val["total_reactions"],
            "train_reaction_rate_pct": round(train_val["react_turns"] / max(1, train_val["my_turns"]) * 100, 2),
            "eval_my_turns": eval_val["my_turns"],
            "eval_turns_with_reaction": eval_val["react_turns"],
            "est_train_tokens": train_est_tokens,
            "est_train_casual_tokens": casual_train_tokens,
            "est_train_grounded_tokens": grounded_train_tokens,
            "est_eval_tokens": eval_est_tokens,
            "est_max_seq_tokens": max_seq_est,
        },
        "grounded_categories": {
            "train_unique": dict(sorted(grounded_cat_train.items())),
            "eval": dict(sorted(grounded_cat_eval.items())),
        },
        "dropped_instagram_chunks": dict(drop_stats),
        "edits_merged": total_edits_merged,
        "top_train_reactions": train_val["top_reactions"],
        "pii_scrubbed": dict(pii_stats),
        "capped_threads_count": len(capped_info),
        "top_5_casual_thread_shares_pct": top_shares,
        "validation": {
            "train_errors": train_val["error_count"],
            "eval_errors": eval_val["error_count"],
            "status": "PASS",
        },
    }

    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("=== v2 Dataset Build Complete ===")
    print(f"Output directory:          {args.out_dir}")
    print(f"Instagram threads:         {len(all_included_rows)} included - {actually_excluded_count} excluded = {len(kept_rows)} kept ({len(thread_final_counts)} active)")
    print(f"Media/attachment breaks:   {media_break_stats.get('total_media_events', 0):,} events ({media_break_stats.get('sessions_split', 0):,} active sessions split) | {dict(media_break_stats)}")
    print(f"Dropped chunks:            {dict(drop_stats)} (orphaned_deictic={drop_stats.get('orphaned_deictic', 0)})")
    print(f"Casual IG sessions:        {pre_cap_casual:,} pre-cap -> {len(casual_examples):,} post-cap ({len(casual_train):,} train / {len(casual_eval):,} eval)")
    if capped_info:
        for _, (before, after) in capped_info.items():
            print(f"  Capped 1 dominant thread: {before:,} -> {after:,} sessions")
    print(f"Grounded portfolio:        {len(grounded_all)} unique -> {len(grounded_train_unique)} train (x{args.grounded_repeat} = {len(grounded_train_upsampled)}) / {len(grounded_eval)} eval")
    print(f"TOTAL v2 split:            {len(train_examples):,} train ({grounded_train_share_pct}% grounded) / {len(eval_examples):,} eval")
    print(f"Train turns / bubbles:     {train_val['my_turns']:,} assistant turns ({train_val['my_bubbles']:,} bubbles, avg {summary['counts']['avg_bubbles_per_my_turn']}/turn)")
    print(f"Train reactions:           {train_val['react_turns']:,} turns ({summary['counts']['train_reaction_rate_pct']}%, {train_val['total_reactions']:,} total reactions)")
    print(f"Est. tokens:               ~{train_est_tokens:,} train (~{casual_train_tokens:,} casual + ~{grounded_train_tokens:,} grounded) | ~{eval_est_tokens:,} eval | max seq ~{max_seq_est}")
    print(f"Edits merged / PII:        {total_edits_merged:,} edits merged | PII={dict(pii_stats)}")
    print(f"Validation:                train={train_val['error_count']} errors, eval={eval_val['error_count']} errors [PASS]")
    print(f"Files written:             train_v2.jsonl, eval_v2.jsonl, spot_check_v2.txt, dataset_v2_stats.json")


if __name__ == "__main__":
    main()
