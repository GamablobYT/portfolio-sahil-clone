"""
Rate limiting & chat message logging for sahil.gg.

Automatically uses:
  - Neon / Postgres when `DATABASE_URL` (or `POSTGRES_URL`) is set (via `psycopg`)
  - Local SQLite (`webapp/guestbook.db`, or `/tmp/guestbook.db` on Vercel without Postgres)

Tables created automatically on first use:
  - `rate_limits`: atomic per-IP fixed-window counters shared across serverless instances
  - `chat_logs`: full log of visitor messages, model replies, tools used, reactions, latency & country
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from fastapi import HTTPException, Request

WEBAPP_DIR = Path(__file__).resolve().parent
_IS_VERCEL = os.environ.get("VERCEL") == "1" or bool(os.environ.get("VERCEL_ENV"))
DEFAULT_DB_PATH = Path(
    os.environ.get(
        "GUESTBOOK_DB_PATH",
        "/tmp/guestbook.db" if _IS_VERCEL else str(WEBAPP_DIR / "guestbook.db"),
    )
)

_DB_LOCK = threading.Lock()
_PG_INITIALIZED = False
_SQLITE_INITIALIZED_PATHS: set[str] = set()

# Fail-open in-memory fallback if DB is temporarily unreachable
_FALLBACK_LOCK = threading.Lock()
_FALLBACK_WINDOWS: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))


@dataclass(frozen=True)
class RateLimitRule:
    """Single fixed-window rate limit rule."""

    name: str
    window_seconds: int
    max_requests: int


# Sensible per-IP defaults for sahil.gg endpoints
RATE_LIMIT_RULES: dict[str, tuple[RateLimitRule, ...]] = {
    "chat": (
        RateLimitRule("min", 60, 20),
        RateLimitRule("day", 86400, 150),
    ),
    "chat_card": (
        RateLimitRule("min", 60, 60),
    ),
    "compare_lora": (
        RateLimitRule("min", 60, 10),
        RateLimitRule("day", 86400, 60),
    ),
    "turing_round": (
        RateLimitRule("min", 60, 15),
        RateLimitRule("day", 86400, 90),
    ),
    "date_invite": (
        RateLimitRule("10m", 600, 5),
        RateLimitRule("day", 86400, 20),
    ),
    "guestbook": (
        RateLimitRule("10m", 600, 3),
        RateLimitRule("day", 86400, 10),
    ),
    "ping_sahil": (
        RateLimitRule("10m", 600, 3),
        RateLimitRule("day", 86400, 10),
    ),
    "warmup": (
        RateLimitRule("min", 60, 30),
    ),
    "media": (
        RateLimitRule("min", 60, 60),
    ),
}


def _postgres_url() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def _rate_limiting_disabled() -> bool:
    return os.environ.get("RATE_LIMIT_DISABLED", "").strip().lower() in {"1", "true", "yes"}


@contextmanager
def _connect_sqlite(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path or DEFAULT_DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _connect_pg():
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(_postgres_url(), row_factory=dict_row, connect_timeout=8)


def init_telemetry_db(db_path: Path | None = None) -> None:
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
                        CREATE TABLE IF NOT EXISTS rate_limits (
                            bucket_key TEXT PRIMARY KEY,
                            window_start BIGINT NOT NULL,
                            count INTEGER NOT NULL,
                            expires_at BIGINT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_rate_limits_expires
                        ON rate_limits (expires_at)
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS chat_logs (
                            id SERIAL PRIMARY KEY,
                            created_at TEXT NOT NULL,
                            session_id TEXT NOT NULL DEFAULT '',
                            endpoint TEXT NOT NULL DEFAULT 'chat',
                            client_ip TEXT NOT NULL DEFAULT '',
                            country TEXT NOT NULL DEFAULT '',
                            city TEXT NOT NULL DEFAULT '',
                            user_message TEXT NOT NULL,
                            assistant_reply TEXT NOT NULL DEFAULT '',
                            tools_used TEXT NOT NULL DEFAULT '',
                            reaction TEXT NOT NULL DEFAULT '',
                            mode TEXT NOT NULL DEFAULT '',
                            latency_ms INTEGER NOT NULL DEFAULT 0,
                            error TEXT NOT NULL DEFAULT ''
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_chat_logs_created_at
                        ON chat_logs (created_at DESC)
                        """
                    )
                    cur.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_chat_logs_session_id
                        ON chat_logs (session_id)
                        """
                    )
                conn.commit()
            _PG_INITIALIZED = True
            return

        target = str((db_path or DEFAULT_DB_PATH).resolve())
        if target in _SQLITE_INITIALIZED_PATHS:
            return
        with _connect_sqlite(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rate_limits (
                    bucket_key TEXT PRIMARY KEY,
                    window_start INTEGER NOT NULL,
                    count INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_rate_limits_expires
                ON rate_limits (expires_at)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    endpoint TEXT NOT NULL DEFAULT 'chat',
                    client_ip TEXT NOT NULL DEFAULT '',
                    country TEXT NOT NULL DEFAULT '',
                    city TEXT NOT NULL DEFAULT '',
                    user_message TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL DEFAULT '',
                    tools_used TEXT NOT NULL DEFAULT '',
                    reaction TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT '',
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_logs_created_at
                ON chat_logs (created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_logs_session_id
                ON chat_logs (session_id)
                """
            )
            conn.commit()
        _SQLITE_INITIALIZED_PATHS.add(target)


def get_client_ip(request: Request) -> str:
    """Extract the real client IP behind Vercel's edge proxy."""
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    if real_ip:
        return real_ip[:64]

    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        first = xff.split(",", 1)[0].strip()
        if first:
            return first[:64]

    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"


def get_client_geo(request: Request) -> tuple[str, str]:
    """Read Vercel's automatic edge geolocation headers if present."""
    country = (request.headers.get("x-vercel-ip-country") or "").strip()[:8]
    raw_city = (request.headers.get("x-vercel-ip-city") or "").strip()
    city = urllib.parse.unquote(raw_city)[:64] if raw_city else ""
    return country, city


def _ip_bucket_id(ip: str) -> str:
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:20]


def _format_retry_after(seconds: int) -> str:
    secs = max(1, int(seconds))
    if secs < 60:
        return f"{secs}s"
    mins = (secs + 59) // 60
    if mins < 60:
        return f"{mins} min"
    hrs = (mins + 59) // 60
    return f"{hrs} hr"


def _check_fallback_memory(
    bucket_key: str,
    window_start: int,
    max_requests: int,
) -> tuple[bool, int]:
    with _FALLBACK_LOCK:
        prev_start, prev_count = _FALLBACK_WINDOWS[bucket_key]
        new_count = (prev_count + 1) if prev_start == window_start else 1
        _FALLBACK_WINDOWS[bucket_key] = (window_start, new_count)
        # Keep fallback dict bounded
        if len(_FALLBACK_WINDOWS) > 4096:
            _FALLBACK_WINDOWS.clear()
        return new_count <= max_requests, new_count


def check_rate_limit(
    scope: str,
    client_ip: str,
    rules: tuple[RateLimitRule, ...] | None = None,
    db_path: Path | None = None,
) -> tuple[bool, int, int]:
    """Atomically increment and check fixed-window rate limits for `(scope, client_ip)`.

    Returns `(allowed, retry_after_seconds, remaining_in_tightest_window)`.
    """
    if _rate_limiting_disabled():
        return True, 0, 999

    active_rules = rules if rules is not None else RATE_LIMIT_RULES.get(scope, ())
    if not active_rules:
        return True, 0, 999

    now = int(time.time())
    ip_id = _ip_bucket_id(client_ip or "unknown")
    cleanup = random.random() < 0.02

    try:
        init_telemetry_db(db_path)
        pg_url = _postgres_url()
        worst_retry = 0
        min_remaining = 10**9

        if pg_url:
            with _connect_pg() as conn:
                with conn.cursor() as cur:
                    for rule in active_rules:
                        window_start = now - (now % rule.window_seconds)
                        expires_at = window_start + rule.window_seconds
                        bucket_key = f"{scope}:{rule.name}:{ip_id}"
                        cur.execute(
                            """
                            INSERT INTO rate_limits (bucket_key, window_start, count, expires_at)
                            VALUES (%s, %s, 1, %s)
                            ON CONFLICT (bucket_key) DO UPDATE SET
                                count = CASE
                                    WHEN rate_limits.window_start = EXCLUDED.window_start
                                    THEN rate_limits.count + 1
                                    ELSE 1
                                END,
                                window_start = EXCLUDED.window_start,
                                expires_at = EXCLUDED.expires_at
                            RETURNING count
                            """,
                            (bucket_key, window_start, expires_at),
                        )
                        row = cur.fetchone()
                        cnt = int(row["count"]) if row else 1
                        rem = max(0, rule.max_requests - cnt)
                        min_remaining = min(min_remaining, rem)
                        if cnt > rule.max_requests:
                            worst_retry = max(worst_retry, max(1, expires_at - now))
                    if cleanup:
                        cur.execute("DELETE FROM rate_limits WHERE expires_at < %s", (now - 3600,))
                conn.commit()
        else:
            with _DB_LOCK:
                with _connect_sqlite(db_path) as conn:
                    for rule in active_rules:
                        window_start = now - (now % rule.window_seconds)
                        expires_at = window_start + rule.window_seconds
                        bucket_key = f"{scope}:{rule.name}:{ip_id}"
                        row = conn.execute(
                            """
                            INSERT INTO rate_limits (bucket_key, window_start, count, expires_at)
                            VALUES (?, ?, 1, ?)
                            ON CONFLICT (bucket_key) DO UPDATE SET
                                count = CASE
                                    WHEN rate_limits.window_start = excluded.window_start
                                    THEN rate_limits.count + 1
                                    ELSE 1
                                END,
                                window_start = excluded.window_start,
                                expires_at = excluded.expires_at
                            RETURNING count
                            """,
                            (bucket_key, window_start, expires_at),
                        ).fetchone()
                        cnt = int(row["count"]) if row else 1
                        rem = max(0, rule.max_requests - cnt)
                        min_remaining = min(min_remaining, rem)
                        if cnt > rule.max_requests:
                            worst_retry = max(worst_retry, max(1, expires_at - now))
                    if cleanup:
                        conn.execute("DELETE FROM rate_limits WHERE expires_at < ?", (now - 3600,))
                    conn.commit()

        if worst_retry > 0:
            return False, worst_retry, 0
        return True, 0, min_remaining

    except Exception as exc:
        print(f"[rate-limit] DB error, falling back to in-memory limiter: {exc}", file=sys.stderr)
        worst_retry = 0
        min_remaining = 10**9
        for rule in active_rules:
            window_start = now - (now % rule.window_seconds)
            expires_at = window_start + rule.window_seconds
            bucket_key = f"{scope}:{rule.name}:{ip_id}"
            ok, cnt = _check_fallback_memory(bucket_key, window_start, rule.max_requests)
            min_remaining = min(min_remaining, max(0, rule.max_requests - cnt))
            if not ok:
                worst_retry = max(worst_retry, max(1, expires_at - now))
        if worst_retry > 0:
            return False, worst_retry, 0
        return True, 0, min_remaining


def enforce_rate_limit(
    request: Request,
    scope: str,
    *,
    friendly_label: str = "requests",
    db_path: Path | None = None,
) -> None:
    """Check rate limit for `request` and raise HTTP 429 with `Retry-After` if exceeded."""
    client_ip = get_client_ip(request)
    allowed, retry_after, _ = check_rate_limit(scope, client_ip, db_path=db_path)
    if not allowed:
        wait_str = _format_retry_after(retry_after)
        raise HTTPException(
            status_code=429,
            detail=f"Whoa slow down — too many {friendly_label}. Try again in {wait_str}.",
            headers={"Retry-After": str(retry_after)},
        )


def log_chat_event(
    *,
    user_message: str,
    assistant_reply: str = "",
    endpoint: str = "chat",
    session_id: str = "",
    client_ip: str = "",
    country: str = "",
    city: str = "",
    tools_used: list[str] | None = None,
    reaction: str = "",
    mode: str = "",
    latency_ms: int = 0,
    error: str = "",
    db_path: Path | None = None,
) -> None:
    """Persist a visitor/model interaction to Postgres (or SQLite locally) and print a structured Vercel log."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clean_session = (session_id or "").strip()[:64]
    clean_endpoint = (endpoint or "chat").strip()[:32]
    clean_ip = (client_ip or "").strip()[:64]
    clean_country = (country or "").strip()[:8]
    clean_city = (city or "").strip()[:64]
    clean_user = (user_message or "").strip()[:4000]
    clean_reply = (assistant_reply or "").strip()[:4000]
    clean_tools = ",".join(str(t).strip() for t in (tools_used or []) if str(t).strip())[:200]
    clean_reaction = (reaction or "").strip()[:16]
    clean_mode = (mode or "").strip()[:16]
    clean_latency = max(0, int(latency_ms or 0))
    clean_error = (error or "").strip()[:500]

    # Always emit a compact structured line to stdout so it's live-searchable in Vercel Logs
    try:
        log_obj = {
            "event": "chat_log",
            "ts": created_at,
            "endpoint": clean_endpoint,
            "session": clean_session[:12],
            "geo": f"{clean_city},{clean_country}".strip(","),
            "mode": clean_mode,
            "tools": clean_tools,
            "reaction": clean_reaction,
            "latency_ms": clean_latency,
            "user": clean_user[:300],
            "reply": clean_reply[:300],
        }
        if clean_error:
            log_obj["error"] = clean_error[:200]
        print(json.dumps(log_obj, ensure_ascii=False), flush=True)
    except Exception:
        pass

    # Persist full message & response to Postgres / SQLite
    try:
        init_telemetry_db(db_path)
        if _postgres_url():
            with _connect_pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO chat_logs (
                            created_at, session_id, endpoint, client_ip, country, city,
                            user_message, assistant_reply, tools_used, reaction,
                            mode, latency_ms, error
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            created_at,
                            clean_session,
                            clean_endpoint,
                            clean_ip,
                            clean_country,
                            clean_city,
                            clean_user,
                            clean_reply,
                            clean_tools,
                            clean_reaction,
                            clean_mode,
                            clean_latency,
                            clean_error,
                        ),
                    )
                conn.commit()
        else:
            with _DB_LOCK:
                with _connect_sqlite(db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO chat_logs (
                            created_at, session_id, endpoint, client_ip, country, city,
                            user_message, assistant_reply, tools_used, reaction,
                            mode, latency_ms, error
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            created_at,
                            clean_session,
                            clean_endpoint,
                            clean_ip,
                            clean_country,
                            clean_city,
                            clean_user,
                            clean_reply,
                            clean_tools,
                            clean_reaction,
                            clean_mode,
                            clean_latency,
                            clean_error,
                        ),
                    )
                    conn.commit()
    except Exception as exc:
        print(f"[chat-log] Failed to persist log entry: {exc}", file=sys.stderr)


def list_chat_logs(
    limit: int = 50,
    offset: int = 0,
    endpoint: str | None = None,
    session_id: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query recent logged chat interactions (newest first)."""
    init_telemetry_db(db_path)
    safe_limit = min(max(1, int(limit)), 200)
    safe_offset = max(0, int(offset))

    where_clauses: list[str] = []
    params: list[Any] = []
    if endpoint and endpoint.strip():
        where_clauses.append("endpoint = %s" if _postgres_url() else "endpoint = ?")
        params.append(endpoint.strip())
    if session_id and session_id.strip():
        where_clauses.append("session_id = %s" if _postgres_url() else "session_id = ?")
        params.append(session_id.strip())

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    if _postgres_url():
        with _connect_pg() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, created_at, session_id, endpoint, client_ip, country, city,
                           user_message, assistant_reply, tools_used, reaction,
                           mode, latency_ms, error
                    FROM chat_logs
                    {where_sql}
                    ORDER BY id DESC
                    LIMIT %s OFFSET %s
                    """,
                    (*params, safe_limit, safe_offset),
                )
                return [dict(row) for row in cur.fetchall()]

    with _DB_LOCK:
        with _connect_sqlite(db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT id, created_at, session_id, endpoint, client_ip, country, city,
                       user_message, assistant_reply, tools_used, reaction,
                       mode, latency_ms, error
                FROM chat_logs
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (*params, safe_limit, safe_offset),
            ).fetchall()
    return [dict(row) for row in rows]
