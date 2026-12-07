"""
Phase 1 — Step 1: Audit Instagram inbox & generate threads_summary.csv.

What this script does:
1. Reads all inbox thread folders in `your_instagram_activity/messages/inbox/`.
2. Merges multi-file threads (`message_1.json`, `message_2.json`, ...) and sorts chronologically.
3. Fixes Instagram's UTF-8-as-Latin-1 mojibake bug so emojis and punctuation are clean.
4. Filters out Instagram system/event noise (likes, reactions, attachment notices, call logs).
5. Cross-references `connections/followers_and_following/close_friends.json` to pre-flag
   likely close friends.
6. Writes `project_hmm/threads_summary.csv` (UTF-8 with BOM so Excel renders emojis cleanly)
   sorted by your message count, with editable `include` and `tag` columns for your manual pass.

Usage:
    python project_hmm/step1_build_thread_summary.py
    python project_hmm/step1_build_thread_summary.py --since 2024-01-01 --min-msgs 20
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
from collections import Counter

from ig_utils import load_close_friends, load_thread


DEFAULT_EXPORT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MY_NAME = "Sahil Manchanda v2.3"


def ts_to_date(ts_ms: int) -> str:
    return dt.datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")


def ts_to_year(ts_ms: int) -> int:
    return dt.datetime.fromtimestamp(ts_ms / 1000).year


def main() -> None:
    parser = argparse.ArgumentParser(description="Build threads_summary.csv from Instagram export.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="Path to extracted Instagram export root.")
    parser.add_argument("--my-name", default=DEFAULT_MY_NAME, help="Your exact sender_name in the export.")
    parser.add_argument("--since", default="2024-01-01", help="Cutoff date (YYYY-MM-DD) for counting 'recent' messages.")
    parser.add_argument("--min-msgs", type=int, default=20, help="Min clean messages from you to default include=yes.")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "threads_summary.csv"),
        help="Output CSV path.",
    )
    args = parser.parse_args()

    inbox_dir = os.path.join(args.export_root, "your_instagram_activity", "messages", "inbox")
    cf_path = os.path.join(args.export_root, "connections", "followers_and_following", "close_friends.json")

    if not os.path.isdir(inbox_dir):
        raise FileNotFoundError(f"Inbox directory not found: {inbox_dir}")

    since_dt = dt.datetime.strptime(args.since, "%Y-%m-%d")
    since_ts_ms = int(since_dt.timestamp() * 1000)

    cf_usernames, cf_names = load_close_friends(cf_path)

    rows: list[dict[str, object]] = []
    my_msgs_by_year: Counter[int] = Counter()
    total_raw_msgs = 0
    total_system_removed = 0
    total_my_clean = 0
    total_my_recent = 0
    close_friends_matched = 0

    thread_dirs = [
        os.path.join(inbox_dir, name)
        for name in sorted(os.listdir(inbox_dir))
        if os.path.isdir(os.path.join(inbox_dir, name))
    ]

    for tdir in thread_dirs:
        thread = load_thread(tdir)
        msgs = thread["messages"]
        if not msgs:
            continue

        total_raw_msgs += len(msgs)
        clean_msgs = [m for m in msgs if not m["is_system"]]
        total_system_removed += len(msgs) - len(clean_msgs)

        my_clean = [m for m in clean_msgs if m["sender_name"] == args.my_name]
        their_clean = [m for m in clean_msgs if m["sender_name"] != args.my_name]
        my_recent = [m for m in my_clean if m["timestamp_ms"] >= since_ts_ms]

        for m in my_clean:
            my_msgs_by_year[ts_to_year(m["timestamp_ms"])] += 1

        my_chars = sum(len(m["content"].strip()) for m in my_clean)
        avg_len = round(my_chars / len(my_clean), 1) if my_clean else 0.0

        num_participants = len(thread["participants"])
        is_group = num_participants > 2

        # Cross-reference close_friends.json against both folder slug and participant names
        slug = re.sub(r"_\d+$", "", thread["folder"]).lower()
        other_names = {p.lower() for p in thread["participants"] if p != args.my_name}
        title_lower = thread["title"].lower()
        in_cf = (
            (not is_group)
            and (
                slug in cf_usernames
                or title_lower in cf_names
                or title_lower in cf_usernames
                or bool(other_names & cf_names)
            )
        )
        if in_cf:
            close_friends_matched += 1

        first_date = ts_to_date(msgs[0]["timestamp_ms"])
        last_date = ts_to_date(msgs[-1]["timestamp_ms"])

        # Smart editable defaults:
        # - Include 1-on-1 threads where you sent >= min_msgs clean messages and had activity since cutoff
        # - Default group chats to "no" (you can flip any specific group chat to "yes" manually)
        default_include = "yes" if (not is_group and len(my_clean) >= args.min_msgs and len(my_recent) > 0) else "no"
        if is_group:
            default_tag = "group"
        elif in_cf:
            default_tag = "close_friend"
        else:
            default_tag = "friend"

        total_my_clean += len(my_clean)
        total_my_recent += len(my_recent)

        rows.append(
            {
                "thread_folder": thread["folder"],
                "title": thread["title"],
                "is_group": "yes" if is_group else "no",
                "num_participants": num_participants,
                "in_close_friends": "yes" if in_cf else "no",
                "my_clean_msgs": len(my_clean),
                "my_recent_msgs": len(my_recent),
                "their_clean_msgs": len(their_clean),
                "my_total_chars": my_chars,
                "avg_msg_len": avg_len,
                "first_date": first_date,
                "last_date": last_date,
                "share_of_my_msgs_pct": 0.0,  # filled in below
                "include": default_include,
                "tag": default_tag,
                "notes": "",
            }
        )

    # Compute each thread's share of your total clean messages & sort largest first
    for row in rows:
        count = int(row["my_clean_msgs"])
        row["share_of_my_msgs_pct"] = round((count / total_my_clean) * 100, 2) if total_my_clean else 0.0

    rows.sort(key=lambda r: (int(r["my_clean_msgs"]), int(r["their_clean_msgs"])), reverse=True)

    fieldnames = [
        "thread_folder",
        "title",
        "is_group",
        "num_participants",
        "in_close_friends",
        "my_clean_msgs",
        "my_recent_msgs",
        "their_clean_msgs",
        "my_total_chars",
        "avg_msg_len",
        "first_date",
        "last_date",
        "share_of_my_msgs_pct",
        "include",
        "tag",
        "notes",
    ]

    # utf-8-sig writes a UTF-8 BOM so Excel on Windows displays emojis/Unicode properly
    with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    included_rows = [r for r in rows if r["include"] == "yes"]
    included_recent = sum(int(r["my_recent_msgs"]) for r in included_rows)
    included_all = sum(int(r["my_clean_msgs"]) for r in included_rows)

    print("=== Phase 1 Thread Audit Complete ===")
    print(f"CSV written to:            {args.out}")
    print(f"Threads scanned:           {len(rows)}")
    print(f"Raw messages scanned:      {total_raw_msgs:,}")
    print(f"System/non-text stripped:  {total_system_removed:,} ({total_system_removed / max(1, total_raw_msgs) * 100:.1f}%)")
    print(f"Your clean text msgs:      {total_my_clean:,}")
    print(f"Your clean msgs >= {args.since}: {total_my_recent:,}")
    print(f"Close friends matched:     {close_friends_matched} / {len(cf_usernames)} usernames")
    print(
        f"Default include=yes:       {len(included_rows)} threads "
        f"({included_all:,} total clean msgs, {included_recent:,} since {args.since})"
    )
    print("\nYour clean text messages by year:")
    for year in sorted(my_msgs_by_year):
        bar = "#" * max(1, int(my_msgs_by_year[year] / max(my_msgs_by_year.values()) * 30))
        print(f"  {year}: {my_msgs_by_year[year]:>6,}  {bar}")


if __name__ == "__main__":
    main()
