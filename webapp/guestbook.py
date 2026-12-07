"""
Guestbook & Direct Ping store for sahil.gg.

Automatically uses:
  - Neon / Postgres when `DATABASE_URL` (or `POSTGRES_URL`) is set (via `psycopg`)
  - Local SQLite (`webapp/guestbook.db`) when running locally without Postgres
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WEBAPP_DIR = Path(__file__).resolve().parent
_IS_VERCEL = os.environ.get("VERCEL") == "1" or bool(os.environ.get("VERCEL_ENV"))
DEFAULT_DB_PATH = Path(
    os.environ.get(
        "GUESTBOOK_DB_PATH",
        "/tmp/guestbook.db" if _IS_VERCEL else str(WEBAPP_DIR / "guestbook.db"),
    )
)

ALLOWED_VIBES = {"recruiter", "dev", "friend", "vibing", "date"}
ALLOWED_PING_REASONS = {"hiring", "collab", "hello", "date"}
_HANDLE_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]")
_DB_LOCK = threading.Lock()
_PG_INITIALIZED = False
_WRITE_HITS: deque[float] = deque(maxlen=40)
_PING_HITS: deque[float] = deque(maxlen=30)


def _postgres_url() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def _connect_sqlite(db_path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DEFAULT_DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _connect_pg():
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(_postgres_url(), row_factory=dict_row, connect_timeout=8)


def init_db(db_path: Path | None = None) -> None:
    global _PG_INITIALIZED
    pg_url = _postgres_url()
    with _DB_LOCK:
        if pg_url:
            if _PG_INITIALIZED:
                return
            with _connect_pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS guestbook_entries (
                            id SERIAL PRIMARY KEY,
                            name TEXT NOT NULL,
                            handle TEXT NOT NULL DEFAULT '',
                            vibe TEXT NOT NULL DEFAULT 'vibing',
                            message TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS pings (
                            id SERIAL PRIMARY KEY,
                            name TEXT NOT NULL,
                            contact TEXT NOT NULL,
                            reason TEXT NOT NULL DEFAULT 'hello',
                            message TEXT NOT NULL,
                            chat_summary TEXT NOT NULL DEFAULT '',
                            delivered_via TEXT NOT NULL DEFAULT 'postgres',
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                conn.commit()
            _PG_INITIALIZED = True
            return

        with _connect_sqlite(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS guestbook_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    handle TEXT NOT NULL DEFAULT '',
                    vibe TEXT NOT NULL DEFAULT 'vibing',
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    contact TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT 'hello',
                    message TEXT NOT NULL,
                    chat_summary TEXT NOT NULL DEFAULT '',
                    delivered_via TEXT NOT NULL DEFAULT 'sqlite',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()


def list_entries(limit: int = 24, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    safe_limit = min(max(1, int(limit)), 100)
    if _postgres_url():
        with _connect_pg() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, name, handle, vibe, message, created_at
                    FROM guestbook_entries
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                )
                return [dict(row) for row in cur.fetchall()]

    with _DB_LOCK:
        with _connect_sqlite(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, name, handle, vibe, message, created_at
                FROM guestbook_entries
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
    return [dict(row) for row in rows]


def count_entries(db_path: Path | None = None) -> int:
    init_db(db_path)
    if _postgres_url():
        with _connect_pg() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM guestbook_entries")
                row = cur.fetchone()
                return int(row["cnt"]) if row else 0

    with _DB_LOCK:
        with _connect_sqlite(db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM guestbook_entries").fetchone()
    return int(row["cnt"]) if row else 0


def add_entry(
    name: str,
    message: str,
    handle: str = "",
    vibe: str = "vibing",
    db_path: Path | None = None,
) -> dict[str, Any]:
    init_db(db_path)

    clean_name = re.sub(r"\s+", " ", (name or "").strip())[:48]
    clean_msg = re.sub(r"\s+", " ", (message or "").strip())[:280]
    clean_handle = _HANDLE_CLEAN_RE.sub("", (handle or "").strip().lstrip("@"))[:30]
    clean_vibe = (vibe or "vibing").strip().lower()
    if clean_vibe not in ALLOWED_VIBES:
        clean_vibe = "vibing"

    if not clean_name:
        raise ValueError("Name is required.")
    if not clean_msg:
        raise ValueError("Message cannot be empty.")

    now_mono = time.monotonic()
    with _DB_LOCK:
        while _WRITE_HITS and now_mono - _WRITE_HITS[0] > 60.0:
            _WRITE_HITS.popleft()
        if len(_WRITE_HITS) >= 15:
            raise ValueError("Too many guestbook posts right now — try again in a minute.")
        _WRITE_HITS.append(now_mono)

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if _postgres_url():
        with _connect_pg() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO guestbook_entries (name, handle, vibe, message, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (clean_name, clean_handle, clean_vibe, clean_msg, created_at),
                )
                row = cur.fetchone()
                entry_id = int(row["id"])
            conn.commit()
    else:
        with _DB_LOCK:
            with _connect_sqlite(db_path) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO guestbook_entries (name, handle, vibe, message, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_handle, clean_vibe, clean_msg, created_at),
                )
                entry_id = int(cur.lastrowid)
                conn.commit()

    return {
        "id": entry_id,
        "name": clean_name,
        "handle": clean_handle,
        "vibe": clean_vibe,
        "message": clean_msg,
        "created_at": created_at,
    }


def _post_json(url: str, payload: dict[str, Any], timeout: float = 4.0) -> bool:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "SahilGG/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, ssl.SSLError) as exc:
        reason = getattr(exc, "reason", exc)
        if "CERTIFICATE_VERIFY_FAILED" in f"{exc} {reason}" or isinstance(reason, ssl.SSLCertVerificationError):
            ctx = ssl._create_unverified_context()
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    return 200 <= getattr(resp, "status", 200) < 300
            except Exception:
                return False
        return False
    except Exception:
        return False


def send_ping(
    name: str,
    contact: str,
    message: str,
    reason: str = "hello",
    chat_summary: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Store a visitor ping in Postgres/SQLite and forward to Sahil's Telegram / Discord if configured."""
    init_db(db_path)

    clean_name = re.sub(r"\s+", " ", (name or "").strip())[:60]
    clean_contact = re.sub(r"\s+", " ", (contact or "").strip())[:100]
    clean_msg = re.sub(r"\s+", " ", (message or "").strip())[:600]
    clean_reason = (reason or "hello").strip().lower()
    if clean_reason not in ALLOWED_PING_REASONS:
        clean_reason = "hello"
    clean_summary = (chat_summary or "").strip()[:500]

    if not clean_name:
        raise ValueError("Please enter your name.")
    if not clean_contact:
        raise ValueError("Please include a way for Sahil to reply (email, @instagram, X, etc.).")
    if not clean_msg:
        raise ValueError("Please write a short message.")

    now_mono = time.monotonic()
    with _DB_LOCK:
        while _PING_HITS and now_mono - _PING_HITS[0] > 60.0:
            _PING_HITS.popleft()
        if len(_PING_HITS) >= 6:
            raise ValueError("Too many pings right now — try again in a minute.")
        _PING_HITS.append(now_mono)

    reason_labels = {
        "hiring": "Hiring / Role",
        "collab": "Startup / Collab",
        "hello": "Saying Hi",
        "date": "Date / Hangout",
    }
    text_lines = [
        f"PING FROM sahil.gg ({reason_labels.get(clean_reason, clean_reason)})",
        f"From: {clean_name} ({clean_contact})",
        f"Message: {clean_msg}",
    ]
    if clean_summary:
        text_lines.append(f"Chat context:\n{clean_summary}")
    full_text = "\n".join(text_lines)

    storage_tag = "postgres" if _postgres_url() else "sqlite"
    channels: list[str] = [storage_tag]
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        if _post_json(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            {"chat_id": tg_chat, "text": full_text[:4000]},
        ):
            channels.append("telegram")

    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        discord_uid = os.environ.get("DISCORD_USER_ID", "").strip()
        prefix = f"<@{discord_uid}>\n" if discord_uid.isdigit() else ""
        allowed = {"users": [discord_uid]} if discord_uid.isdigit() else {"parse": []}
        if _post_json(
            discord_url,
            {"content": f"{prefix}{full_text}"[:1950], "allowed_mentions": allowed},
        ):
            channels.append("discord")

    delivered_via = ",".join(channels)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if _postgres_url():
        with _connect_pg() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO pings (name, contact, reason, message, chat_summary, delivered_via, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (clean_name, clean_contact, clean_reason, clean_msg, clean_summary, delivered_via, created_at),
                )
                row = cur.fetchone()
                ping_id = int(row["id"])
            conn.commit()
    else:
        with _DB_LOCK:
            with _connect_sqlite(db_path) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO pings (name, contact, reason, message, chat_summary, delivered_via, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_contact, clean_reason, clean_msg, clean_summary, delivered_via, created_at),
                )
                ping_id = int(cur.lastrowid)
                conn.commit()

    return {
        "ok": True,
        "id": ping_id,
        "delivered_via": channels,
        "created_at": created_at,
    }
