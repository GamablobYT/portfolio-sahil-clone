"""
Shared utilities for cleaning and loading an Instagram JSON data export.

Handles four real-world quirks in Meta's JSON exports:
1. Mojibake encoding: Meta encodes UTF-8 bytes as Latin-1 escape sequences inside JSON
   (e.g. emojis and curly quotes show up as '\\u00f0\\u009f...' or '\\u00e2\\u0080...').
2. Multi-file threads: Large threads (>10,000 messages) are split across message_1.json,
   message_2.json, etc., stored newest-first inside each file.
3. System / event noise: Reactions, likes, attachment placeholders, call logs, and
   group theme/nickname changes are stored directly inside the `content` field.
4. Close friends list: Uses Meta's newer `label_values` schema (Name + Username).
"""

from __future__ import annotations

import difflib
import glob
import json
import os
import re
from typing import Any


# Regexes matching Instagram's auto-generated event text stored inside `content`.
# These are NOT things a human actually typed.
SYSTEM_MESSAGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^Liked a message(?:\s+you sent)?$", re.IGNORECASE),
    re.compile(r"^.+?\s+liked a message(?:\s+you sent)?$", re.IGNORECASE),
    re.compile(r"^Reacted\s+.+?\s+to your message\s*$", re.IGNORECASE),
    re.compile(r"^.+?\s+reacted\s+.+?\s+to your message\s*$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+sent an attachment\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+sent a sticker\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+sent a (?:reel|post) by\s+\S+\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+shared a story\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+replied to (?:your|their) story\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+started (?:a video chat|an audio call)\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+missed (?:a video chat|an audio call|your call)\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+ended the (?:video chat|audio call)\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+joined the (?:video chat|audio call)\.?$", re.IGNORECASE),
    re.compile(r"^(?:Video chat|Audio call)\s+(?:started|ended)\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+changed the theme\b.*$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+changed the group photo\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+(?:added|removed)\s+.+?\s+(?:to|from) the group\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+added participants\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+left the group\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+named the group\b.*$", re.IGNORECASE),
    re.compile(
        r"^(?:You|.+?)\s+(?:set|cleared|removed)\s+(?:your|the|their own|his own|her own|.+?'s)\s+nickname(?:\s+.*|\.?)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:You|.+?)\s+took a screenshot\.?$", re.IGNORECASE),
    re.compile(r"^(?:(?:You|.+?)\s+)?sent a voice message\.?$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+turned (?:on|off) the group invitation link\b.*$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+created a poll\b.*$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+voted for\s+.+?\s+in the poll:.*$", re.IGNORECASE),
    re.compile(r"^(?:You|.+?)\s+(?:pinned|unpinned) a message\.?$", re.IGNORECASE),
    # Catches Instagram's newer interactive widgets (doodles, sticker-on-message, etc.)
    re.compile(r"^.*Update your app to view\.\s*Update$", re.IGNORECASE),
    re.compile(r"^This account can't receive your message\b.*$", re.IGNORECASE),
    re.compile(r"^You can't message this account\b.*$", re.IGNORECASE),
]

RE_EDITED_SUFFIX = re.compile(r"\s*\(edited\)\s*$", re.IGNORECASE)


def normalize_reaction_emoji(emoji: str | None) -> str:
    """Fix mojibake and unify visually identical emoji variants (e.g. '❤' -> '❤️')."""
    clean = fix_mojibake(emoji).strip()
    if clean == "\u2764":
        return "\u2764\ufe0f"
    return clean


def fix_mojibake(text: str | None) -> str:
    """Fix Meta's UTF-8-encoded-as-Latin-1 mojibake bug safely.

    Example:
        '\\u00f0\\u009f\\u0098\\u0082' -> '😂'
        'don\\u00e2\\u0080\\u0099t'   -> 'don’t'
    """
    if not text:
        return ""
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        # Fallback: decode contiguous Latin-1 byte runs without crashing if a
        # string already contains true non-Latin-1 Unicode characters.
        out: list[str] = []
        buf: list[str] = []

        def flush() -> None:
            if not buf:
                return
            chunk = "".join(buf)
            buf.clear()
            try:
                out.append(chunk.encode("latin1").decode("utf-8"))
            except (UnicodeEncodeError, UnicodeDecodeError):
                out.append(chunk)

        for ch in text:
            if ord(ch) <= 0xFF:
                buf.append(ch)
            else:
                flush()
                out.append(ch)
        flush()
        return "".join(out)


def is_system_or_non_text_message(msg: dict[str, Any], clean_content: str) -> bool:
    """Return True if a message has no real human-typed text."""
    if msg.get("is_unsent"):
        return True
    if "call_duration" in msg:
        return True
    text = clean_content.strip()
    if not text:
        return True
    for pattern in SYSTEM_MESSAGE_PATTERNS:
        if pattern.match(text):
            return True
    return False


def load_close_friends(close_friends_path: str) -> tuple[set[str], set[str]]:
    """Return (lowercased_usernames, lowercased_display_names) from close_friends.json."""
    usernames: set[str] = set()
    names: set[str] = set()

    if not os.path.isfile(close_friends_path):
        return usernames, names

    with open(close_friends_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # Support both newer list-of-label_values format and legacy dict format
    if isinstance(data, list):
        for item in data:
            for lv in item.get("label_values", []):
                label = lv.get("label", "").lower()
                val = fix_mojibake(lv.get("value", "")).strip().lower()
                if not val:
                    continue
                if label == "username":
                    usernames.add(val)
                elif label == "name":
                    names.add(val)
    elif isinstance(data, dict):
        for entry in data.get("relationships_close_friends", []):
            for sld in entry.get("string_list_data", []):
                val = fix_mojibake(sld.get("value", "")).strip().lower()
                if val:
                    usernames.add(val)

    return usernames, names


def load_thread(thread_dir: str) -> dict[str, Any]:
    """Load and merge all message_*.json files in one inbox thread folder.

    Returns a dict with:
        folder: folder basename
        title: decoded thread title
        participants: sorted list of decoded participant names
        messages: list of normalized dicts sorted chronologically (oldest -> newest)
    """
    msg_files = sorted(glob.glob(os.path.join(thread_dir, "message_*.json")))
    title = ""
    participants_set: set[str] = set()
    raw_messages: list[dict[str, Any]] = []

    for path in msg_files:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        if not title and data.get("title"):
            title = fix_mojibake(data["title"]).strip()

        for p in data.get("participants", []):
            name = fix_mojibake(p.get("name", "")).strip()
            if name:
                participants_set.add(name)

        for m in data.get("messages", []):
            sender = fix_mojibake(m.get("sender_name", "")).strip()
            content = fix_mojibake(m.get("content", ""))
            ts = m.get("timestamp_ms")
            if ts is None:
                continue
            reactions: list[dict[str, str]] = []
            for r in m.get("reactions", []):
                rxn = normalize_reaction_emoji(r.get("reaction"))
                actor = fix_mojibake(r.get("actor", "")).strip()
                if rxn and actor:
                    reactions.append({"actor": actor, "reaction": rxn})

            raw_messages.append(
                {
                    "sender_name": sender,
                    "timestamp_ms": int(ts),
                    "content": content,
                    "is_system": is_system_or_non_text_message(m, content),
                    "has_share": "share" in m,
                    "has_media": any(k in m for k in ("photos", "videos", "audio_files", "gifs")),
                    "reactions": reactions,
                }
            )

    # Sort oldest -> newest (Meta exports newest -> oldest)
    raw_messages.sort(key=lambda x: x["timestamp_ms"])

    # Deduplicate any identical overlapping messages across split JSON files
    deduped: list[dict[str, Any]] = []
    seen_last: tuple[int, str, str] | None = None
    for m in raw_messages:
        key = (m["timestamp_ms"], m["sender_name"], m["content"])
        if key == seen_last:
            continue
        seen_last = key
        deduped.append(m)

    # Reconcile Instagram edited messages:
    # Meta exports BOTH the original message and a follow-up "<new text> (edited)" within 15 mins.
    # We replace the original message in-place with the cleaned edited text and drop the duplicate.
    reconciled, edits_merged = reconcile_edited_messages(deduped)

    return {
        "folder": os.path.basename(thread_dir),
        "title": title or os.path.basename(thread_dir),
        "participants": sorted(participants_set),
        "messages": reconciled,
        "num_files": len(msg_files),
        "edits_merged": edits_merged,
    }


def reconcile_edited_messages(
    messages: list[dict[str, Any]],
    edit_window_ms: int = 15 * 60 * 1000,
) -> tuple[list[dict[str, Any]], int]:
    """Merge Meta's duplicate '<text> (edited)' records back onto their original message.

    When a user edits a DM on Instagram (allowed within 15 minutes), Meta's JSON export keeps
    the original unedited message AND appends a second message ending in '(edited)'.
    """
    out: list[dict[str, Any]] = []
    edits_merged = 0

    for msg in messages:
        content = msg["content"]
        if not msg["is_system"] and RE_EDITED_SUFFIX.search(content):
            cleaned_text = RE_EDITED_SUFFIX.sub("", content).strip()
            if not cleaned_text:
                continue

            # Look back through recent messages within Instagram's 15-minute edit window
            best_idx: int | None = None
            best_score = 0.0
            immediate_prev_idx: int | None = None

            for back in range(len(out) - 1, max(-1, len(out) - 15), -1):
                prev = out[back]
                delta_ms = msg["timestamp_ms"] - prev["timestamp_ms"]
                if delta_ms > edit_window_ms:
                    break
                if prev["is_system"] or prev["sender_name"] != msg["sender_name"]:
                    continue

                if immediate_prev_idx is None and delta_ms <= 60_000 and back == len(out) - 1:
                    immediate_prev_idx = back

                score = difflib.SequenceMatcher(
                    None, prev["content"].strip().lower(), cleaned_text.lower()
                ).ratio()
                if score > best_score:
                    best_score = score
                    best_idx = back

            # Prefer clear character-similarity match (catches typo fixes & partial rewrites);
            # fall back to the immediately preceding message from the same sender if <= 60s ago
            # (catches complete 1-word rewrites like "yes" -> "nah").
            target_idx: int | None = None
            if best_idx is not None and best_score >= 0.40:
                target_idx = best_idx
            elif immediate_prev_idx is not None:
                target_idx = immediate_prev_idx

            if target_idx is not None:
                merged_rxns = list(out[target_idx].get("reactions", []))
                for r in msg.get("reactions", []):
                    if r not in merged_rxns:
                        merged_rxns.append(r)
                out[target_idx] = {**out[target_idx], "content": cleaned_text, "reactions": merged_rxns}
                edits_merged += 1
                continue

            # No matching original found (e.g., original was outside window): keep cleaned text
            out.append({**msg, "content": cleaned_text})
        else:
            out.append(msg)

    return out, edits_merged
