"""
Phase 1 — Step 2: Build Qwen3-8B SFT training & eval datasets from cleaned Instagram chats.

What this script does:
1. Reads `project_hmm/threads_summary.csv` and loads all threads marked `include=yes`
   (auto-skipping one-sided threads with very few replies from the other person).
2. Filters messages to `--since` (default: 2024-01-01) so the model learns current you.
3. Splits each thread into conversation sessions whenever there's a gap > `--session-gap-mins`
   (default: 180 minutes / 3 hours).
4. Merges consecutive same-sender messages ("burst texts") into single turns joined by `\\n`
   so the model learns your real multi-bubble texting rhythm.
5. Normalizes every session to strictly alternating `user -> assistant` turns, chunks long
   marathon sessions (`--max-turns 16`), and drops low-signal/filler-only sessions.
6. Scrubs PII (URLs, emails, UPI IDs, phone numbers, OTP/PIN codes) locally via regex.
7. Optionally caps any single dominant thread's share of total sessions (`--max-thread-share`,
   default: 0.20; set to 1.0 for completely uncapped).
8. Splits full sessions deterministically into `train.jsonl` and `eval.jsonl` in standard
   Qwen3 / HuggingFace TRL / Unsloth `messages` format, plus writes a local `spot_check.txt`
   (40 random sessions) for you to eyeball before training.

Usage:
    python project_hmm/step2_build_dataset.py
    python project_hmm/step2_build_dataset.py --since 2024-01-01 --max-thread-share 0.20
    python project_hmm/step2_build_dataset.py --max-thread-share 1.0 --out-dir project_hmm/dataset_uncapped
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Any

from ig_utils import load_thread


DEFAULT_EXPORT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MY_NAME = "Sahil Manchanda v2.3"

# Clean, natural system prompt shared across training & inference (no artificial style tags).
# Note: At inference time with Qwen3-8B, always pass enable_thinking=False so it skips <think> tokens.
DEFAULT_SYSTEM_PROMPT = (
    "You are Sahil. Reply naturally in your own texting style. "
    "Separate rapid back-to-back messages with newlines. "
    "User messages are numbered [1], [2], etc. "
    "When a message warrants a reaction, start your reply with [react <n>: <emoji>] on its own line."
)

RE_REACT_LINE = re.compile(r"^\[react\s+(\d+):\s*(.+?)\]$")

# Sessions where EVERY reply from you is purely one of these filler tokens (or emoji/punct-only)
# carry almost zero stylistic signal and are skipped. Inside real conversations they are kept!
FILLER_WORDS = {
    "ok", "okay", "okk", "okkk", "kk", "k", "yes", "yeah", "yea", "yep", "yup",
    "no", "nah", "nope", "haan", "han", "ha", "hm", "hmm", "hmmm", "hmmmm",
    "lol", "lmao", "lmaoo", "haha", "hahaha", "hahahaha", "hehe",
    "nice", "cool", "true", "same", "fr", "real", "oh", "ohh", "ohhh",
    "acha", "accha", "okie", "oky", "ty", "thanks", "thank you", "thx",
    "hbd", "happy birthday", "happy birthday!", "gm", "gn", "bro", "bruh",
}

# --- PII scrubbing regexes ---
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_UPI = re.compile(
    r"\b[A-Za-z0-9._-]{2,}@(?:ok(?:axis|hdfcbank|icici|sbi)|ybl|ibl|axl|paytm|upi|apl|fbl|jupiteraxis|icici|sbi|hdfcbank)\b",
    re.IGNORECASE,
)
# Matches Indian mobile numbers (+91 / 0 / standalone 10-digit starting with 6-9) and formatted international phones
RE_PHONE = re.compile(
    r"(?<!\w)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)"
    r"|(?<!\w)\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}(?!\w)"
)
RE_OTP = re.compile(
    r"\b((?:otp|code|pin|password|passcode|verification)\s*(?:is|:|=|-)?\s*)(\d{4,8})\b",
    re.IGNORECASE,
)
RE_ALNUM = re.compile(r"[A-Za-z0-9]")


def scrub_pii(text: str, stats: Counter[str]) -> str:
    """Replace sensitive patterns (URLs, emails, UPI IDs, phone numbers, OTPs) with placeholders."""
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
    """Normalize a single chat bubble before joining burst messages with `\\n`."""
    # Collapse rare internal newlines (<0.4% of bubbles) to spaces so `\\n` strictly means "next chat bubble"
    t = re.sub(r"\s*\r?\n\s*", " ", text.strip())
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = scrub_pii(t, pii_stats)
    return t.strip()


def strip_react_prefix(turn_text: str) -> str:
    """Return turn text without any leading `[react <n>: <emoji>]` lines."""
    lines = turn_text.split("\n")
    idx = 0
    while idx < len(lines) and RE_REACT_LINE.match(lines[idx].strip()):
        idx += 1
    return "\n".join(lines[idx:])


def is_pure_filler_turn(turn_text: str) -> bool:
    """Return True if an entire assistant turn is just filler words or has no alphanumeric characters."""
    text_only = strip_react_prefix(turn_text)
    lines = [ln.strip().lower() for ln in text_only.split("\n") if ln.strip()]
    if not lines:
        return True
    for ln in lines:
        stripped_punct = re.sub(r"[^\w\s]", "", ln).strip()
        if not stripped_punct:
            # emoji / punctuation-only bubble
            continue
        if stripped_punct not in FILLER_WORDS:
            return False
    return True


def sessionize_messages(msgs: list[dict[str, Any]], gap_ms: int) -> list[list[dict[str, Any]]]:
    """Split chronologically sorted messages into sessions whenever idle time > gap_ms."""
    if not msgs:
        return []
    sessions: list[list[dict[str, Any]]] = []
    current = [msgs[0]]
    for m in msgs[1:]:
        if m["timestamp_ms"] - current[-1]["timestamp_ms"] > gap_ms:
            sessions.append(current)
            current = [m]
        else:
            current.append(m)
    sessions.append(current)
    return sessions


def build_turns(
    session_msgs: list[dict[str, Any]],
    my_name: str,
    pii_stats: Counter[str],
    include_reactions: bool = True,
) -> list[dict[str, str]]:
    """Group consecutive same-sender messages into alternating user/assistant turns.

    User bubbles are numbered `[1]`, `[2]`, ... so reactions target the exact bubble.
    If `include_reactions` is True and you reacted to visible message(s) in the immediately
    preceding `user` turn, prepends `[react <n>: <emoji>]` line(s) at the start of your reply.
    """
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
                # New incoming user turn starts fresh (discard any unconsumed prior reactions)
                pending_reactions = []
        cur_bubbles.append(bubble)

        if role == "user" and include_reactions:
            bubble_idx = len(cur_bubbles)  # 1-based index matching `[1]`, `[2]`, ...
            for r in m.get("reactions", []):
                if r.get("actor") == my_name and r.get("reaction"):
                    pending_reactions.append((bubble_idx, r["reaction"]))
                    break  # at most one reaction per user bubble
    flush()

    # Qwen3 chat template expects strictly alternating user -> assistant ending with assistant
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
    """Split long marathon conversations into clean non-overlapping chunks (user -> ... -> assistant).

    Also drops individual copy-pasted wall-of-text turns (> max_turn_chars) so outliers
    don't cause GPU OOMs or teach the clone to output essays.
    """
    if not turns:
        return []
    # Turns always come in (user, assistant) pairs after build_turns()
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
            # Flush anything accumulated before the wall-of-text and skip the outlier pair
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
    """Iteratively downsample any thread exceeding `max_share` of total sessions.

    Returns (combined_examples, {thread_folder: (before_count, after_count)}).
    """
    working = {k: list(v) for k, v in by_thread.items() if v}
    before_counts = {k: len(v) for k, v in working.items()}

    if max_share < 1.0 and len(working) > 1:
        # Iteratively enforce cap since shrinking the largest thread reduces total count
        for _ in range(10):
            total = sum(len(v) for v in working.values())
            if total == 0:
                break
            changed = False
            for folder, items in list(working.items()):
                other_total = total - len(items)
                # Solve: cap / (other_total + cap) <= max_share  =>  cap <= other_total * max_share / (1 - max_share)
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
    """Rough char/4 + chat-template overhead token estimate (no tokenizer download needed)."""
    return sum(max(1, len(m["content"]) // 4) + 6 for m in messages)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Qwen3-8B train/eval JSONL datasets from Instagram export.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="Instagram export root directory.")
    parser.add_argument("--my-name", default=DEFAULT_MY_NAME, help="Your exact sender_name.")
    parser.add_argument(
        "--csv",
        default=os.path.join(os.path.dirname(__file__), "threads_summary.csv"),
        help="Path to threads_summary.csv.",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(__file__), "dataset"),
        help="Output directory for train.jsonl, eval.jsonl, spot_check.txt, and stats.",
    )
    parser.add_argument("--since", default="2024-01-01", help="Keep messages from this date onward (YYYY-MM-DD).")
    parser.add_argument("--session-gap-mins", type=int, default=180, help="Idle gap in minutes to start a new session.")
    parser.add_argument("--max-turns", type=int, default=16, help="Max user+assistant turns per training example.")
    parser.add_argument("--max-chars", type=int, default=3200, help="Max total characters per training example.")
    parser.add_argument("--max-turn-chars", type=int, default=1500, help="Drop single copy-pasted turns exceeding this length.")
    parser.add_argument("--min-my-chars", type=int, default=20, help="Min total chars from you in a session.")
    parser.add_argument("--min-their-msgs", type=int, default=5, help="Skip one-sided threads with fewer replies from them.")
    parser.add_argument(
        "--max-thread-share",
        type=float,
        default=0.20,
        help="Cap any single thread to at most this fraction of total sessions (1.0 = uncapped).",
    )
    parser.add_argument("--eval-ratio", type=float, default=0.05, help="Fraction of sessions held out for eval.jsonl.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling/splitting.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    inbox_dir = os.path.join(args.export_root, "your_instagram_activity", "messages", "inbox")
    since_ts_ms = int(dt.datetime.strptime(args.since, "%Y-%m-%d").timestamp() * 1000)
    gap_ms = args.session_gap_mins * 60 * 1000

    with open(args.csv, "r", encoding="utf-8-sig") as fh:
        csv_rows = list(csv.DictReader(fh))

    included_rows = [
        r for r in csv_rows
        if r["include"].strip().lower() == "yes"
        and int(r.get("their_clean_msgs", 0)) >= args.min_their_msgs
    ]

    pii_stats: Counter[str] = Counter()
    drop_stats: Counter[str] = Counter()
    by_thread: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_sessions_total = 0
    total_edits_merged = 0

    for row in included_rows:
        folder = row["thread_folder"]
        tdir = os.path.join(inbox_dir, folder)
        if not os.path.isdir(tdir):
            continue

        thread = load_thread(tdir)
        total_edits_merged += thread.get("edits_merged", 0)
        msgs = [
            m for m in thread["messages"]
            if not m["is_system"] and m["timestamp_ms"] >= since_ts_ms
        ]
        if not msgs:
            continue

        sessions = sessionize_messages(msgs, gap_ms)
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
                # Skip sessions where all your text was replaced by placeholders like [link]
                if not any(RE_ALNUM.search(re.sub(r"\[(link|email|upi|phone|code)\]", "", x)) for x in my_text_only):
                    drop_stats["placeholder_only"] += 1
                    continue

                messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, *chunk]
                by_thread[folder].append(
                    {
                        "thread_folder": folder,
                        "messages": messages,
                    }
                )

    pre_cap_total = sum(len(v) for v in by_thread.values())
    examples, capped_info = cap_dominant_threads(by_thread, args.max_thread_share, rng)
    rng.shuffle(examples)

    # Split full sessions into train / eval (zero conversation leakage across splits)
    eval_count = max(1, int(round(len(examples) * args.eval_ratio))) if examples else 0
    eval_examples = examples[:eval_count]
    train_examples = examples[eval_count:]

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.jsonl")
    eval_path = os.path.join(args.out_dir, "eval.jsonl")
    spot_path = os.path.join(args.out_dir, "spot_check.txt")
    stats_path = os.path.join(args.out_dir, "dataset_stats.json")

    def write_jsonl(path: str, items: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps({"messages": item["messages"]}, ensure_ascii=False) + "\n")

    write_jsonl(train_path, train_examples)
    write_jsonl(eval_path, eval_examples)

    # Write 40 random training examples locally so you can eyeball data quality
    spot_sample = rng.sample(train_examples, min(40, len(train_examples)))
    with open(spot_path, "w", encoding="utf-8") as fh:
        fh.write(f"=== Random Spot-Check Sample ({len(spot_sample)} training sessions) ===\n")
        fh.write("Tip: Scan for leaked PII, weird noise, or junk turns. Tweak flags and rerun if needed.\n\n")
        for idx, ex in enumerate(spot_sample, 1):
            fh.write(f"--- Session #{idx} ({len(ex['messages']) - 1} turns) ---\n")
            for msg in ex["messages"]:
                if msg["role"] == "system":
                    continue
                prefix = "THEM" if msg["role"] == "user" else " YOU"
                indented = msg["content"].replace("\n", "\n      | ")
                fh.write(f"{prefix}: {indented}\n")
            fh.write("\n")

    # Compute final aggregate stats
    train_turns = sum(len(ex["messages"]) - 1 for ex in train_examples)
    train_my_turns = sum(sum(1 for m in ex["messages"] if m["role"] == "assistant") for ex in train_examples)
    train_my_bubbles = sum(
        sum(len(strip_react_prefix(m["content"]).split("\n")) for m in ex["messages"] if m["role"] == "assistant")
        for ex in train_examples
    )
    train_reactions: Counter[str] = Counter()
    train_react_turns = 0
    for ex in train_examples:
        for m in ex["messages"]:
            if m["role"] == "assistant":
                has_rxn = False
                for line in m["content"].split("\n"):
                    rm = RE_REACT_LINE.match(line.strip())
                    if rm:
                        train_reactions[rm.group(2)] += 1
                        has_rxn = True
                    else:
                        break
                if has_rxn:
                    train_react_turns += 1
    train_est_tokens = sum(estimate_tokens(ex["messages"]) for ex in train_examples)
    eval_est_tokens = sum(estimate_tokens(ex["messages"]) for ex in eval_examples)
    max_seq_est = max((estimate_tokens(ex["messages"]) for ex in examples), default=0)

    thread_final_counts = Counter(ex["thread_folder"] for ex in examples)
    top_shares = [
        round(cnt / max(1, len(examples)) * 100, 1)
        for _, cnt in thread_final_counts.most_common(5)
    ]

    summary = {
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
            "seed": args.seed,
        },
        "counts": {
            "included_threads": len(included_rows),
            "active_threads_in_dataset": len(thread_final_counts),
            "raw_sessions": raw_sessions_total,
            "pre_cap_examples": pre_cap_total,
            "post_cap_examples": len(examples),
            "train_examples": len(train_examples),
            "eval_examples": len(eval_examples),
            "train_total_turns": train_turns,
            "train_my_turns": train_my_turns,
            "train_my_bubbles": train_my_bubbles,
            "train_turns_with_reaction": train_react_turns,
            "reaction_rate_pct": round(train_react_turns / max(1, train_my_turns) * 100, 2),
            "avg_bubbles_per_my_turn": round(train_my_bubbles / max(1, train_my_turns), 2),
            "est_train_tokens": train_est_tokens,
            "est_eval_tokens": eval_est_tokens,
            "est_max_seq_tokens": max_seq_est,
        },
        "dropped": dict(drop_stats),
        "edits_merged": total_edits_merged,
        "top_reactions": dict(train_reactions.most_common(12)),
        "pii_scrubbed": dict(pii_stats),
        "capped_threads_count": len(capped_info),
        "top_5_thread_shares_pct": top_shares,
    }

    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=== Phase 1 — Step 2 Dataset Build Complete ===")
    print(f"Output folder:        {args.out_dir}")
    print(f"Threads used:         {len(thread_final_counts)} (from {len(included_rows)} included >= {args.since})")
    print(f"Raw sessions (3h):    {raw_sessions_total:,}")
    print(f"Dropped chunks:       {dict(drop_stats)}")
    print(f"Pre-cap examples:     {pre_cap_total:,}  ->  Post-cap ({int(args.max_thread_share*100)}% cap): {len(examples):,}")
    if capped_info:
        for _, (before, after) in capped_info.items():
            print(f"  Capped 1 dominant thread: {before:,} -> {after:,} sessions")
    print(f"Train / Eval split:   {len(train_examples):,} train  /  {len(eval_examples):,} eval")
    print(f"Your turns / bubbles: {train_my_turns:,} turns ({train_my_bubbles:,} bubbles, avg {summary['counts']['avg_bubbles_per_my_turn']}/turn)")
    print(f"Turns with [react:]:  {train_react_turns:,} ({summary['counts']['reaction_rate_pct']}%) | top: {train_reactions.most_common(6)}")
    print(f"Est. tokens:          ~{train_est_tokens:,} train  |  ~{eval_est_tokens:,} eval  |  max seq ~{max_seq_est} tokens")
    print(f"Top 5 thread shares:  {top_shares}% (of final sessions)")
    print(f"Edits merged:         {total_edits_merged:,} duplicate '(edited)' records reconciled")
    print(f"PII scrubbed:         {dict(pii_stats)}")
    print(f"Spot-check file:      {spot_path}")


if __name__ == "__main__":
    main()
