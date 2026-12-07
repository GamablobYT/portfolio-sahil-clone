"""
v2 Dataset Cleanup — Step 1: Flag dating-app / match small-talk opener threads.

Scans all `include=yes` threads from `project_hmm/threads_summary.csv` (2024+ messages
via `ig_utils.load_thread`) and detects threads that look like short-lived match /
dating-app intro conversations so they can be excluded from v2 fine-tuning.

Because Sahil texts in rapid multi-bubble bursts (e.g. "btw" / "do you" / "play any video games"),
consecutive messages from the same sender within 5 minutes are burst-joined before matching
opener regexes.

Outputs:
    project_hmm/dataset_v2/flagged_threads_report.csv (UTF-8-SIG for Excel)

Usage:
    python project_hmm/v2_data/flag_opener_threads.py
    python project_hmm/v2_data/flag_opener_threads.py --since 2024-01-01
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import sys
from collections import Counter
from typing import Any

# Allow importing ig_utils from project_hmm/
PROJECT_HMM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_HMM_DIR not in sys.path:
    sys.path.insert(0, PROJECT_HMM_DIR)

from ig_utils import load_thread  # noqa: E402

DEFAULT_EXPORT_ROOT = os.path.abspath(os.path.join(PROJECT_HMM_DIR, ".."))
DEFAULT_CSV = os.path.join(PROJECT_HMM_DIR, "threads_summary.csv")
DEFAULT_OUT_CSV = os.path.join(PROJECT_HMM_DIR, "dataset_v2", "flagged_threads_report.csv")
DEFAULT_MY_NAME = "Sahil Manchanda v2.3"

# Threads that must NEVER be auto-flagged (core voice / close friends)
# Optional comma-separated protected thread titles (set via PROTECTED_THREADS env var locally)
PROTECTED_TITLES_LOWER = {
    t.strip().lower()
    for t in os.environ.get("PROTECTED_THREADS", "").split(",")
    if t.strip()
}

# Concrete, transparent regex patterns for Sahil's repeated intro / match small-talk phrases.
# Checked against burst-merged consecutive Sahil turns (within 5 mins) in 2024+ messages.
SAHIL_OPENER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("play_video_games", re.compile(r"\bplay\s+any\s+(?:video\s*)?games?\b", re.IGNORECASE)),
    (
        "do_you_play_games",
        re.compile(
            r"\b(?:do\s+(?:you|u)|u)\s+play\b.{0,35}\bgames?\b|\bwhat\s+(?:video\s*)?games?\s+(?:do\s+)?(?:you|u)\s+play\b",
            re.IGNORECASE,
        ),
    ),
    (
        "which_ones_play",
        re.compile(r"\bwhich\s+ones?\b.{0,25}\bplay\b|\bplay\s+most\s+often\b", re.IGNORECASE),
    ),
    (
        "havent_played_anything",
        re.compile(r"\bhaven['’]?t\s+played\s+(?:anything|any|in\s+like)\b|\bnot\s+played\b.{0,20}\byears?\b", re.IGNORECASE),
    ),
    (
        "what_do_you_do",
        re.compile(r"\bwhat\s+do\s+(?:you|u)\s+do\b|\bwhat\s+(?:do\s+)?(?:you|u)\s+study\b", re.IGNORECASE),
    ),
    (
        "what_kind_of_music",
        re.compile(
            r"\bwhat\s+(?:kind|type|genre)?\s*(?:of\s+)?music\b|\b(?:who|what)\s+do\s+(?:you|u)\s+listen\s+to\b",
            re.IGNORECASE,
        ),
    ),
    (
        "where_are_you_from",
        re.compile(r"\bwhere\s+(?:are\s+you|r\s+u|are\s+u|u)\s+from\b|\bwhere\s+do\s+(?:you|u)\s+live\b", re.IGNORECASE),
    ),
    ("nice_to_meet", re.compile(r"\bnice\s+to\s+meet\s*(?:you|u)?\b", re.IGNORECASE)),
]

# Explicit dating-app / match keywords.
MATCH_APP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hinge", re.compile(r"\bhinge\b", re.IGNORECASE)),
    ("bumble", re.compile(r"\bbumble\b", re.IGNORECASE)),
    ("tinder", re.compile(r"\btinder\b", re.IGNORECASE)),
    ("matched", re.compile(r"\b(?:we\s+)?matched\b|\bmatched\s+(?:on|with)\b", re.IGNORECASE)),
]

VG_SCRIPT_KEYS = {
    "play_video_games",
    "do_you_play_games",
    "which_ones_play",
    "havent_played_anything",
}


def merge_bursts(msgs: list[dict[str, Any]], gap_ms: int = 5 * 60 * 1000) -> list[tuple[str, str]]:
    """Join consecutive messages from the same sender within `gap_ms` into single text chunks."""
    merged: list[tuple[str, str]] = []
    cur_sender: str | None = None
    cur_ts = 0
    cur_parts: list[str] = []

    for m in msgs:
        txt = m["content"].strip()
        if not txt:
            continue
        if m["sender_name"] == cur_sender and (m["timestamp_ms"] - cur_ts) <= gap_ms:
            cur_parts.append(txt)
            cur_ts = m["timestamp_ms"]
        else:
            if cur_sender is not None and cur_parts:
                merged.append((cur_sender, " ".join(cur_parts)))
            cur_sender = m["sender_name"]
            cur_ts = m["timestamp_ms"]
            cur_parts = [txt]

    if cur_sender is not None and cur_parts:
        merged.append((cur_sender, " ".join(cur_parts)))
    return merged


def analyze_thread(
    row: dict[str, str],
    inbox_dir: str,
    my_name: str,
    since_ts_ms: int,
) -> dict[str, Any] | None:
    folder = row["thread_folder"]
    tdir = os.path.join(inbox_dir, folder)
    if not os.path.isdir(tdir):
        return None

    thread = load_thread(tdir)
    msgs = [
        m for m in thread["messages"]
        if not m["is_system"] and m["timestamp_ms"] >= since_ts_ms
    ]
    if not msgs:
        return None

    my_msgs = [m for m in msgs if m["sender_name"] == my_name]
    if not my_msgs:
        return None

    # Calendar span across 2024+ messages + unique active calendar days
    first_ts = msgs[0]["timestamp_ms"]
    last_ts = msgs[-1]["timestamp_ms"]
    span_days = max(1, int(round((last_ts - first_ts) / 86_400_000)) + 1)
    unique_active_days = len(
        {dt.datetime.fromtimestamp(m["timestamp_ms"] / 1000).date() for m in msgs}
    )

    try:
        csv_first = dt.date.fromisoformat(row["first_date"])
        csv_last = dt.date.fromisoformat(row["last_date"])
        total_span_days = max(1, (csv_last - csv_first).days + 1)
    except Exception:
        total_span_days = span_days

    my_recent_msgs = len(my_msgs)
    my_clean_msgs = int(row.get("my_clean_msgs", my_recent_msgs))
    in_close_friends = row.get("in_close_friends", "no").strip().lower() == "yes"
    title = row.get("title", "").strip() or thread["title"]

    # Burst-merge consecutive turns so multi-bubble openers ("btw" / "do you" / "play any video games") match
    bursts = merge_bursts(msgs)
    my_bursts = [txt for sender, txt in bursts if sender == my_name]

    opener_hit_counts: Counter[str] = Counter()
    for txt in my_bursts:
        for name, pat in SAHIL_OPENER_PATTERNS:
            matches = pat.findall(txt)
            if matches:
                opener_hit_counts[name] += len(matches)

    # Scan messages for dating-app / match keywords (track early first-80-msg mentions + full-thread mentions)
    early_match_hits: Counter[str] = Counter()
    all_match_hits: Counter[str] = Counter()
    for idx, m in enumerate(msgs):
        txt = m["content"]
        for name, pat in MATCH_APP_PATTERNS:
            if pat.search(txt):
                all_match_hits[name] += 1
                if idx < 80:
                    early_match_hits[name] += 1

    sahil_opener_total = sum(opener_hit_counts.values())
    early_match_total = sum(early_match_hits.values())
    all_match_total = sum(all_match_hits.values())
    vg_script_hits = sum(opener_hit_counts[k] for k in VG_SCRIPT_KEYS)
    total_opener_hits = sahil_opener_total + early_match_total

    # Core protection rules
    title_lower = title.lower()
    folder_lower = folder.lower()
    is_protected_named = (
        title_lower in PROTECTED_TITLES_LOWER
        or any(folder_lower.startswith(p + "_") for p in PROTECTED_TITLES_LOWER)
    )
    is_long_close_friend = (
        in_close_friends and total_span_days > 180 and my_clean_msgs > 1000
    )

    reasons: list[str] = []
    flagged = False

    if is_protected_named:
        flagged = False
    elif is_long_close_friend:
        # Never auto-flag long-running close friends unless explicitly extreme early match-app density
        if early_match_total >= 4 and sahil_opener_total >= 2:
            flagged = True
            reasons.append("long_close_friend_high_match_keywords")
    elif in_close_friends:
        # Close friends often gossip about dating apps; only flag if genuinely short-lived AND Sahil ran openers
        if span_days <= 45 and 15 <= my_recent_msgs <= 350 and sahil_opener_total >= 1:
            flagged = True
            reasons.append(f"cf_short_span({span_days}d)+mod_msgs({my_recent_msgs})+sahil_opener({sahil_opener_total})")
        elif early_match_total >= 3 and sahil_opener_total >= 2:
            flagged = True
            reasons.append(f"cf_high_match_and_opener({total_opener_hits})")
    else:
        # Non-close-friend heuristics:
        # Short-lived active thread (<= 45d calendar span, OR <= 15 unique active days within a 1-year total span)
        is_short_lifespan = span_days <= 45 or (unique_active_days <= 15 and total_span_days <= 365)

        # Rule 1: Short-lifespan + moderate-message thread with >= 1 opener or match-app hit
        if (
            is_short_lifespan
            and 15 <= my_recent_msgs <= 350
            and (total_opener_hits >= 1 or all_match_total >= 1)
        ):
            flagged = True
            reasons.append(f"short_lifespan({span_days}d/{unique_active_days}act)+mod_msgs({my_recent_msgs})+hit")

        # Rule 2: Short-lifespan + low-message thread (<15 msgs) with >= 1 opener/early-match hit
        elif (
            (span_days <= 45 or (unique_active_days <= 7 and total_span_days <= 365))
            and my_recent_msgs < 15
            and total_opener_hits >= 1
        ):
            flagged = True
            reasons.append(f"short_lifespan({span_days}d/{unique_active_days}act)+low_msgs({my_recent_msgs})+hit")

        # Rule 3: >= 2 opener/early-match hits in any non-close-friend thread
        if total_opener_hits >= 2 and total_span_days <= 730:
            flagged = True
            reasons.append(f"non_cf+multi_opener_hits({total_opener_hits})")

        # Rule 4: Direct video-game small-talk opener script in a non-close-friend thread
        if vg_script_hits >= 1 and my_recent_msgs <= 600:
            flagged = True
            reasons.append(f"non_cf+vg_opener_script({vg_script_hits})")

        # Rule 5: Explicit early dating-app mention (first 80 msgs) in a recent non-close-friend thread
        if early_match_total >= 1 and my_recent_msgs <= 600 and total_span_days <= 730:
            flagged = True
            reasons.append(f"non_cf+early_match_app({early_match_total})")

    # Build transparent hit detail string (category=count only — ZERO private message text)
    hit_parts: list[str] = []
    for k, v in opener_hit_counts.most_common():
        hit_parts.append(f"{k}:{v}")
    for k, v in early_match_hits.most_common():
        hit_parts.append(f"early_{k}:{v}")
    if not early_match_hits and all_match_hits and flagged:
        for k, v in all_match_hits.most_common():
            hit_parts.append(f"any_{k}:{v}")

    reported_hits = (
        sahil_opener_total + (early_match_total if early_match_total > 0 else all_match_total)
        if flagged
        else total_opener_hits
    )

    return {
        "thread_folder": folder,
        "title": title,
        "in_close_friends": "yes" if in_close_friends else "no",
        "my_recent_msgs": my_recent_msgs,
        "active_days": span_days,
        "unique_active_days": unique_active_days,
        "opener_hits": reported_hits,
        "reasons": "; ".join(reasons) + (f" [{', '.join(hit_parts)}]" if hit_parts else ""),
        "raw_reasons": reasons,
        "hit_keys": (
            list(opener_hit_counts.keys())
            + [f"early_{k}" for k in early_match_hits.keys()]
            + ([f"any_{k}" for k in all_match_hits.keys()] if not early_match_hits and flagged else [])
        ),
        "flagged": flagged,
        "exclude": "yes" if flagged else "no",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag dating-app / match opener threads for v2 cleanup.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="Instagram export root directory.")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to threads_summary.csv.")
    parser.add_argument("--out-csv", default=DEFAULT_OUT_CSV, help="Output path for flagged_threads_report.csv.")
    parser.add_argument("--my-name", default=DEFAULT_MY_NAME, help="Your exact sender_name.")
    parser.add_argument("--since", default="2024-01-01", help="Only inspect messages from this date onward.")
    parser.add_argument("--min-their-msgs", type=int, default=5, help="Match step2 min_their_msgs filter.")
    args = parser.parse_args()

    inbox_dir = os.path.join(args.export_root, "your_instagram_activity", "messages", "inbox")
    since_ts_ms = int(dt.datetime.strptime(args.since, "%Y-%m-%d").timestamp() * 1000)

    with open(args.csv, "r", encoding="utf-8-sig") as fh:
        csv_rows = list(csv.DictReader(fh))

    included_rows = [
        r for r in csv_rows
        if r["include"].strip().lower() == "yes"
        and int(r.get("their_clean_msgs", 0)) >= args.min_their_msgs
    ]

    analyzed: list[dict[str, Any]] = []
    for row in included_rows:
        res = analyze_thread(row, inbox_dir, args.my_name, since_ts_ms)
        if res is not None:
            analyzed.append(res)

    flagged_rows = [r for r in analyzed if r["flagged"]]
    flagged_rows.sort(key=lambda r: (-r["opener_hits"], -r["my_recent_msgs"]))

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fieldnames = [
        "thread_folder",
        "title",
        "in_close_friends",
        "my_recent_msgs",
        "active_days",
        "opener_hits",
        "reasons",
        "exclude",
    ]
    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in flagged_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    total_recent_msgs = sum(r["my_recent_msgs"] for r in analyzed)
    removed_msgs = sum(r["my_recent_msgs"] for r in flagged_rows)
    reason_counts: Counter[str] = Counter()
    hit_key_counts: Counter[str] = Counter()
    for r in flagged_rows:
        for rr in r["raw_reasons"]:
            reason_counts[rr.split("(")[0]] += 1
        for hk in r["hit_keys"]:
            hit_key_counts[hk] += 1

    cf_flagged = sum(1 for r in flagged_rows if r["in_close_friends"] == "yes")

    print("=== v2 Dataset Cleanup — Flag Opener Threads Summary ===")
    print(f"Scanned included threads (2024+ active): {len(analyzed)} (from {len(included_rows)} CSV include=yes)")
    print(f"Flagged threads (exclude=yes):           {len(flagged_rows)} ({len(flagged_rows)/max(1, len(analyzed))*100:.1f}%)")
    print(f"  - Close-friend threads flagged:        {cf_flagged}")
    print(f"  - Non-close-friend threads flagged:    {len(flagged_rows) - cf_flagged}")
    print(f"Sahil 2024+ msgs removed:                {removed_msgs:,} / {total_recent_msgs:,} ({removed_msgs/max(1, total_recent_msgs)*100:.1f}%)")
    print(f"Top trigger rules:                       {reason_counts.most_common(6)}")
    print(f"Top phrase/keyword categories:           {hit_key_counts.most_common(12)}")
    print(f"Report written to:                       {args.out_csv}")


if __name__ == "__main__":
    main()
