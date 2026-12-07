"""Portfolio data loader and tool implementations for the 2-Stage Clone Web App.

Loads structured personal data dynamically from `../portfolio_data/profile.json`,
resolves local media paths safely under `/media/photos/`, and exposes the 6
Generative UI tools used by Stage 1 (Tool Router) and Stage 2 (Voice LoRA).
"""

from __future__ import annotations

import base64
import hashlib
import html as html_lib
import json
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import guestbook

WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent
PORTFOLIO_DIR = PROJECT_ROOT / "portfolio_data"
PROFILE_PATH = PORTFOLIO_DIR / "profile.json"
PHOTOS_DIR = PORTFOLIO_DIR / "photos"

_URL_RE = re.compile(r"(https?://[^\s)]+)(?:\s*\(([^)]+)\))?")
_IG_USERNAME_RE = re.compile(r"^[A-Za-z0-9._]{1,30}$")
_OG_IMAGE_RE = re.compile(
    r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']|'
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
    re.IGNORECASE,
)
_IMG_MAGIC: dict[str, tuple[bytes, ...]] = {
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/webp": (b"RIFF",),
    "image/gif": (b"GIF87a", b"GIF89a"),
}

def _normalize_base_url(raw: str | None, default: str) -> str:
    """Clean accidental double-pasted URLs like 'https://a.comhttps://a.com'."""
    val = (raw or "").strip()
    if not val:
        return default
    parts = [p.strip() for p in re.split(r"(?=https?://)", val, flags=re.IGNORECASE) if p.strip()]
    if parts:
        return parts[0].rstrip("/")
    return val.rstrip("/")


DATE_BRIDGE_URL = _normalize_base_url(os.environ.get("DATE_BRIDGE_URL"), "https://date.sahil.gg")
DATE_BRIDGE_SECRET = (os.environ.get("DATE_BRIDGE_SECRET") or "local-clone-bridge-dev").strip()

DEFAULT_RAPIDAPI_IG_PROVIDERS: list[dict[str, str]] = [
    {
        "host": "instagram-looter2.p.rapidapi.com",
        "url_template": (
            "https://instagram-looter2.p.rapidapi.com/profile2"
            "?username={username}&fields=profile_pic_url,profile_pic_url_hd,hd_profile_pic_url_info"
        ),
    },
]

TOOL_STATUS_MESSAGES: dict[str, str] = {
    "get_bio": "Pulling up Sahil's bio...",
    "get_projects": "Pulling up projects...",
    "get_experience": "Pulling up experience & stack...",
    "get_photos": "Grabbing photos...",
    "get_vibe": "Pulling up interests & vibe...",
    "get_contact": "Pulling up links & contact...",
    "create_date_invite": "Minting a date.sahil.gg Date Pass...",
    "inspect_pipeline": "Opening 2-Stage LoRA X-Ray...",
    "open_guestbook": "Opening Sahil's Guestbook...",
    "compare_lora": "Loading Base vs. Sahil LoRA Split...",
    "ping_sahil": "Opening direct ping to real Sahil...",
    "play_turing": "Loading Mini Turing Test...",
}


def load_profile() -> dict[str, Any]:
    """Read profile.json fresh from disk so edits reflect immediately."""
    with PROFILE_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_photo_url(raw_path: str | None) -> str | None:
    """Convert a local relative photo path into `/media/photos/<name>`.

    Returns `None` if empty or if the local file does not exist on disk.
    Preserves external `http://` / `https://` URLs as-is.
    """
    if not raw_path or not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    if cleaned.startswith(("http://", "https://")):
        return cleaned

    normalized = cleaned.replace("\\", "/").lstrip("./")
    if normalized.lower().startswith("photos/"):
        rel_name = normalized[len("photos/") :]
    else:
        rel_name = normalized

    if not rel_name:
        return None

    try:
        photos_root = PHOTOS_DIR.resolve()
        candidate = (photos_root / rel_name).resolve()
        # Prevent path traversal outside portfolio_data/photos
        candidate.relative_to(photos_root)
    except (ValueError, OSError):
        return None

    if not candidate.is_file():
        return None

    rel_posix = candidate.relative_to(photos_root).as_posix()
    return f"/media/photos/{rel_posix}"


def parse_link(raw_value: str | None) -> dict[str, str] | None:
    """Parse a link string that may contain a trailing parenthetical note.

    Example:
        "https://deploybutton.io (will be deployed here soon)"
        -> {"url": "https://deploybutton.io", "note": "will be deployed here soon", "raw": ...}
    """
    if not raw_value or not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    match = _URL_RE.search(cleaned)
    if match:
        url = match.group(1).strip()
        note = (match.group(2) or "").strip()
        return {"url": url, "note": note, "raw": cleaned}
    return {"url": cleaned, "note": "", "raw": cleaned}


def _clean_str_list(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    return [str(item).strip() for item in items if isinstance(item, str) and item.strip()]


def get_bio() -> dict[str, Any]:
    """Return Sahil's bio card payload and grounded context text."""
    profile = load_profile()
    bio = profile.get("bio", {})

    avatar_url = resolve_photo_url(bio.get("avatar_photo"))
    data = {
        "full_name": bio.get("full_name", "Sahil"),
        "nickname": bio.get("nickname", ""),
        "headline": bio.get("headline", ""),
        "location": bio.get("location", ""),
        "age_or_year": bio.get("age_or_year", ""),
        "short_summary": bio.get("short_summary", ""),
        "looking_for": bio.get("looking_for", ""),
        "status": bio.get("status", ""),
        "avatar_url": avatar_url,
    }

    lines = [
        "[BIO]",
        f"Name: {data['full_name']}" + (f" (nickname: {data['nickname']})" if data["nickname"] else ""),
    ]
    if data["age_or_year"]:
        lines.append(f"Age: {data['age_or_year']}")
    if data["location"]:
        lines.append(f"Location: {data['location']}")
    if data["headline"]:
        lines.append(f"Headline: {data['headline']}")
    if data["short_summary"]:
        lines.append(f"About: {data['short_summary']}")
    if data["status"]:
        lines.append(f"Current status: {data['status']}")
    if data["looking_for"]:
        lines.append(f"Looking for: {data['looking_for']}")

    return {
        "card_type": "bio",
        "data": data,
        "context_text": "\n".join(lines),
    }


def get_projects(featured_only: bool = False, query: str | None = None) -> dict[str, Any]:
    """Return Sahil's projects filtered optionally by featured flag or search query."""
    profile = load_profile()
    raw_projects = profile.get("projects", [])

    q = (query or "").strip().lower()
    matched: list[dict[str, Any]] = []
    query_fallback = False

    if q:
        q_tokens = [tok for tok in re.split(r"[\s,./_-]+", q) if len(tok) >= 2]
        for proj in raw_projects:
            haystack = " ".join(
                [
                    str(proj.get("id", "")),
                    str(proj.get("name", "")),
                    str(proj.get("tagline", "")),
                    str(proj.get("description", "")),
                    str(proj.get("why_i_built_it", "")),
                    str(proj.get("my_honest_take", "")),
                    " ".join(_clean_str_list(proj.get("tech_stack"))),
                    " ".join(_clean_str_list(proj.get("highlights"))),
                ]
            ).lower()
            if q in haystack or (q_tokens and all(tok in haystack for tok in q_tokens)):
                matched.append(proj)
        if not matched:
            query_fallback = True
            matched = list(raw_projects)
    else:
        matched = list(raw_projects)

    if featured_only and not q:
        featured = [p for p in matched if p.get("featured")]
        if featured:
            matched = featured

    projects_out: list[dict[str, Any]] = []
    ctx_lines = ["[PROJECTS]"]

    for proj in matched:
        raw_links = proj.get("links") or {}
        cleaned_links: dict[str, str] = {}
        parsed_links: dict[str, dict[str, str]] = {}
        for k, v in raw_links.items():
            parsed = parse_link(v)
            if parsed:
                cleaned_links[k] = parsed["raw"]
                parsed_links[k] = parsed

        highlights = _clean_str_list(proj.get("highlights"))
        tech_stack = _clean_str_list(proj.get("tech_stack"))
        image_url = resolve_photo_url(proj.get("image"))

        item = {
            "id": proj.get("id", ""),
            "name": proj.get("name", ""),
            "tagline": (proj.get("tagline") or "").strip(),
            "description": (proj.get("description") or "").strip(),
            "why_i_built_it": (proj.get("why_i_built_it") or "").strip(),
            "my_honest_take": (proj.get("my_honest_take") or "").strip(),
            "tech_stack": tech_stack,
            "highlights": highlights,
            "status": (proj.get("status") or "").strip(),
            "year": str(proj.get("year") or "").strip(),
            "featured": bool(proj.get("featured", False)),
            "image_url": image_url,
            "links": cleaned_links,
            "parsed_links": parsed_links,
        }
        projects_out.append(item)

        header = f"- {item['name']}"
        meta = [m for m in [item["status"], item["year"]] if m]
        if meta:
            header += f" ({', '.join(meta)})"
        ctx_lines.append(header)
        if item["tagline"]:
            ctx_lines.append(f"  Tagline: {item['tagline']}")
        if item["description"]:
            ctx_lines.append(f"  Details: {item['description']}")
        if item["why_i_built_it"]:
            ctx_lines.append(f"  Why built: {item['why_i_built_it']}")
        if item["my_honest_take"]:
            ctx_lines.append(f"  Honest take: {item['my_honest_take']}")
        if tech_stack:
            ctx_lines.append(f"  Stack: {', '.join(tech_stack)}")
        if highlights:
            ctx_lines.append(f"  Highlights: {'; '.join(highlights)}")
        if cleaned_links:
            links_str = ", ".join(f"{k}: {v}" for k, v in cleaned_links.items())
            ctx_lines.append(f"  Links: {links_str}")

    return {
        "card_type": "projects",
        "data": {
            "projects": projects_out,
            "featured_only": bool(featured_only),
            "query": query or "",
            "query_fallback": query_fallback,
        },
        "context_text": "\n".join(ctx_lines),
    }


def get_experience() -> dict[str, Any]:
    """Return Sahil's work experience, education, and technical skills."""
    profile = load_profile()
    raw_exp = profile.get("experience", [])
    raw_edu = profile.get("education", [])
    raw_skills = profile.get("skills", {})

    experience = []
    for item in raw_exp:
        experience.append(
            {
                "company": (item.get("company") or "").strip(),
                "role": (item.get("role") or "").strip(),
                "period": (item.get("period") or "").strip(),
                "location": (item.get("location") or "").strip(),
                "summary": (item.get("summary") or "").strip(),
                "highlights": _clean_str_list(item.get("highlights")),
                "tech_stack": _clean_str_list(item.get("tech_stack")),
            }
        )

    education = []
    for item in raw_edu:
        education.append(
            {
                "institution": (item.get("institution") or "").strip(),
                "degree": (item.get("degree") or "").strip(),
                "period": (item.get("period") or "").strip(),
                "highlights": _clean_str_list(item.get("highlights")),
            }
        )

    skills = {
        "languages": _clean_str_list(raw_skills.get("languages")),
        "frameworks_and_tools": _clean_str_list(raw_skills.get("frameworks_and_tools")),
        "ml_and_ai": _clean_str_list(raw_skills.get("ml_and_ai")),
        "currently_learning": _clean_str_list(raw_skills.get("currently_learning")),
    }

    ctx_lines = ["[EXPERIENCE]"]
    for exp in experience:
        ctx_lines.append(
            f"- {exp['role']} at {exp['company']} ({exp['period']}"
            + (f", {exp['location']}" if exp["location"] else "")
            + ")"
        )
        if exp["summary"]:
            ctx_lines.append(f"  Summary: {exp['summary']}")
        if exp["highlights"]:
            ctx_lines.append(f"  Highlights: {'; '.join(exp['highlights'])}")
        if exp["tech_stack"]:
            ctx_lines.append(f"  Stack: {', '.join(exp['tech_stack'])}")

    if education:
        ctx_lines.append("[EDUCATION]")
        for edu in education:
            ctx_lines.append(f"- {edu['degree']}, {edu['institution']} ({edu['period']})")
            if edu["highlights"]:
                ctx_lines.append(f"  Notes: {'; '.join(edu['highlights'])}")

    ctx_lines.append("[SKILLS]")
    for label, key in [
        ("Languages", "languages"),
        ("Frameworks & Tools", "frameworks_and_tools"),
        ("ML & AI", "ml_and_ai"),
        ("Currently Learning", "currently_learning"),
    ]:
        vals = skills.get(key) or []
        if vals:
            ctx_lines.append(f"- {label}: {', '.join(vals)}")

    return {
        "card_type": "experience",
        "data": {
            "experience": experience,
            "education": education,
            "skills": skills,
        },
        "context_text": "\n".join(ctx_lines),
    }


_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".ogg"}


def _detect_media_type(url: str) -> str:
    ext = Path(url.split("?", 1)[0]).suffix.lower()
    return "video" if ext in _VIDEO_EXTENSIONS else "image"


def get_photos(category: str | None = None) -> dict[str, Any]:
    """Return existing local photos & videos with preserved `preferred_shape` metadata."""
    profile = load_profile()
    raw_photos = profile.get("photos", [])

    available: list[dict[str, Any]] = []
    for photo in raw_photos:
        url = resolve_photo_url(photo.get("file"))
        if not url:
            # Cleanly skip missing local media files
            continue
        shape = (photo.get("preferred_shape") or "default").strip().lower()
        if shape not in {"circle", "default"}:
            shape = "default"
        media_type = _detect_media_type(url)
        available.append(
            {
                "id": (photo.get("id") or "").strip(),
                "url": url,
                "media_type": media_type,
                "category": (photo.get("category") or "life").strip(),
                "caption": (photo.get("caption") or "").strip(),
                "story": (photo.get("story") or "").strip(),
                "tags": _clean_str_list(photo.get("tags")),
                "preferred_shape": shape,
            }
        )

    cat = (category or "").strip().lower()
    if cat:
        filtered = [
            p
            for p in available
            if p["category"].lower() == cat
            or any(cat in t.lower() for t in p["tags"])
            or cat in p["caption"].lower()
            or cat in p["story"].lower()
        ]
        photos_out = filtered if filtered else available
    else:
        photos_out = available

    ctx_lines = ["[PHOTOS & VIDEOS]"]
    for p in photos_out:
        shape_note = " (displayed cropped in a circle)" if p["preferred_shape"] == "circle" else ""
        kind_tag = "[video]" if p["media_type"] == "video" else "[photo]"
        ctx_lines.append(f"- {kind_tag} {p['caption']}{shape_note} [category: {p['category']}]")
        if p["story"]:
            ctx_lines.append(f"  Story: {p['story']}")

    return {
        "card_type": "photos",
        "data": {
            "photos": photos_out,
            "category": category or "",
        },
        "context_text": "\n".join(ctx_lines),
    }


_VIBE_SECTION_ALIASES: dict[str, str] = {
    "all": "all",
    "shows": "shows",
    "show": "shows",
    "movies": "shows",
    "movie": "shows",
    "shows_or_movies": "shows",
    "watch": "shows",
    "tv": "shows",
    "anime": "shows",
    "series": "shows",
    "films": "shows",
    "games": "games",
    "game": "games",
    "gaming": "games",
    "video_games": "games",
    "play": "games",
    "music": "music",
    "kpop": "music",
    "k-pop": "music",
    "songs": "music",
    "song": "music",
    "artists": "music",
    "artist": "music",
    "bands": "music",
    "listen": "music",
    "likes_dislikes": "likes_dislikes",
    "likes": "likes_dislikes",
    "dislikes": "likes_dislikes",
    "like": "likes_dislikes",
    "dislike": "likes_dislikes",
    "obsessions": "likes_dislikes",
    "pet_peeves": "likes_dislikes",
    "fun_facts": "fun_facts",
    "facts": "fun_facts",
    "fact": "fun_facts",
    "trivia": "fun_facts",
    "hot_takes": "fun_facts",
    "takes": "fun_facts",
}

_VIBE_SECTION_TITLES: dict[str, str] = {
    "all": "Vibe & Interests",
    "shows": "Shows & Movies",
    "games": "Games",
    "music": "Music Rotation",
    "likes_dislikes": "Likes & Dislikes",
    "fun_facts": "Fun Facts",
}

VIBE_SECTION_STATUS: dict[str, str] = {
    "all": "Pulling up interests & vibe...",
    "shows": "Pulling up shows & movies...",
    "games": "Pulling up games...",
    "music": "Pulling up music rotation...",
    "likes_dislikes": "Pulling up likes & dislikes...",
    "fun_facts": "Pulling up fun facts...",
}


def normalize_vibe_section(section: str | None) -> str:
    if not section or not isinstance(section, str):
        return "all"
    cleaned = section.strip().lower().replace(" ", "_").replace("-", "_")
    return _VIBE_SECTION_ALIASES.get(cleaned, "all")


def get_vibe(section: str | None = None) -> dict[str, Any]:
    """Return Sahil's vibe data, optionally filtered to a single granular section."""
    profile = load_profile()
    vibe = profile.get("vibe", {})
    currently_into = vibe.get("currently_into", {})

    norm_section = normalize_vibe_section(section)
    section_title = _VIBE_SECTION_TITLES[norm_section]

    all_likes = _clean_str_list(vibe.get("likes"))
    all_dislikes = _clean_str_list(vibe.get("dislikes"))
    all_music = _clean_str_list(currently_into.get("music"))
    all_games = _clean_str_list(currently_into.get("games"))
    all_shows = _clean_str_list(currently_into.get("shows_or_movies"))
    all_obsessions = _clean_str_list(currently_into.get("obsessions"))
    all_facts = _clean_str_list(vibe.get("fun_facts"))
    all_takes = _clean_str_list(vibe.get("hot_takes"))

    include_all = norm_section == "all"
    data = {
        "section": norm_section,
        "section_title": section_title,
        "likes": all_likes if (include_all or norm_section == "likes_dislikes") else [],
        "dislikes": all_dislikes if (include_all or norm_section == "likes_dislikes") else [],
        "currently_into": {
            "music": all_music if (include_all or norm_section == "music") else [],
            "games": all_games if (include_all or norm_section == "games") else [],
            "shows_or_movies": all_shows if (include_all or norm_section == "shows") else [],
            "obsessions": all_obsessions if (include_all or norm_section == "likes_dislikes") else [],
        },
        "fun_facts": all_facts if (include_all or norm_section == "fun_facts") else [],
        "hot_takes": all_takes if (include_all or norm_section == "fun_facts") else [],
    }

    ctx_lines = [f"[{section_title.upper()}]"]
    if data["likes"]:
        ctx_lines.append(f"Likes: {', '.join(data['likes'])}")
    if data["dislikes"]:
        ctx_lines.append(f"Dislikes: {', '.join(data['dislikes'])}")
    ci = data["currently_into"]
    if ci["music"]:
        ctx_lines.append(f"Music: {', '.join(ci['music'])}")
    if ci["games"]:
        ctx_lines.append(f"Games: {', '.join(ci['games'])}")
    if ci["shows_or_movies"]:
        ctx_lines.append(f"Shows & Movies: {', '.join(ci['shows_or_movies'])}")
    if ci["obsessions"]:
        ctx_lines.append(f"Obsessions: {', '.join(ci['obsessions'])}")
    if data["fun_facts"]:
        ctx_lines.append("Fun facts:")
        for fact in data["fun_facts"]:
            ctx_lines.append(f"- {fact}")
    if data["hot_takes"]:
        ctx_lines.append("Hot takes:")
        for take in data["hot_takes"]:
            ctx_lines.append(f"- {take}")

    return {
        "card_type": "vibe",
        "data": data,
        "context_text": "\n".join(ctx_lines),
    }


def get_contact() -> dict[str, Any]:
    """Return Sahil's contact details, emails, and social/project links."""
    profile = load_profile()
    contact = profile.get("contact", {})
    bio = profile.get("bio", {})

    def _clean(key: str) -> str:
        return str(contact.get(key) or "").strip()

    data = {
        "email": _clean("email"),
        "email_alternate": _clean("email_alternate"),
        "github": _clean("github"),
        "linkedin": _clean("linkedin"),
        "instagram": _clean("instagram"),
        "twitter_x": _clean("twitter_x"),
        "website": _clean("website"),
        "website_2": _clean("website_2"),
        "resume_url": _clean("resume_url"),
        "preferred_way_to_reach_me": _clean("preferred_way_to_reach_me"),
        "looking_for": str(bio.get("looking_for") or "").strip(),
    }

    ctx_lines = ["[CONTACT]"]
    if data["preferred_way_to_reach_me"]:
        ctx_lines.append(f"Preferred: {data['preferred_way_to_reach_me']}")
    if data["email"]:
        ctx_lines.append(f"Email: {data['email']}")
    if data["email_alternate"]:
        ctx_lines.append(f"Alternate email: {data['email_alternate']}")
    for label, key in [
        ("Instagram", "instagram"),
        ("X / Twitter", "twitter_x"),
        ("GitHub", "github"),
        ("LinkedIn", "linkedin"),
        ("Website", "website"),
        ("Website 2", "website_2"),
        ("Resume", "resume_url"),
    ]:
        if data[key]:
            ctx_lines.append(f"{label}: {data[key]}")

    return {
        "card_type": "contact",
        "data": data,
        "context_text": "\n".join(ctx_lines),
    }


# ---------------------------------------------------------------------------
# GenUI Tools: Date Pass Bridge, 2-Stage LoRA X-Ray, Vibe Picker, Guestbook
# ---------------------------------------------------------------------------

def _urlopen_with_clock_fallback(req: urllib.request.Request, timeout: float = 6.0) -> bytes:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, ssl.SSLError) as exc:
        reason = getattr(exc, "reason", exc)
        err_text = f"{exc} {reason}"
        if "CERTIFICATE_VERIFY_FAILED" in err_text or isinstance(reason, ssl.SSLCertVerificationError):
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        raise


def _detect_image_mime(raw: bytes) -> str | None:
    if not raw or len(raw) > 1_500_000:
        return None
    for mime, sigs in _IMG_MAGIC.items():
        if raw.startswith(sigs):
            if mime == "image/webp" and raw[8:12] != b"WEBP":
                continue
            return mime
    return None


def _download_image_bytes(img_url: str, timeout: float = 6.0) -> tuple[bytes | None, str | None]:
    if not img_url or not img_url.startswith(("https://", "http://")):
        return None, None
    try:
        img_req = urllib.request.Request(
            img_url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )
        raw = _urlopen_with_clock_fallback(img_req, timeout=timeout)
        mime = _detect_image_mime(raw)
        if mime:
            return raw, mime
    except Exception:
        pass
    return None, None


def _extract_avatar_url_from_json(obj: Any) -> str | None:
    """Recursively locate an Instagram CDN profile picture URL in a RapidAPI JSON response."""
    found: dict[str, str] = {}
    priority = ("profile_pic_url_hd", "hd_profile_pic_url_info", "profile_pic_url", "avatar_url", "avatar")

    def _walk(node: Any, depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(node, dict):
            for key in priority:
                if key in node and key not in found:
                    val = node[key]
                    if isinstance(val, str) and val.startswith(("https://", "http://")):
                        found[key] = val.strip()
                    elif isinstance(val, dict):
                        u = val.get("url")
                        if isinstance(u, str) and u.startswith(("https://", "http://")):
                            found[key] = u.strip()
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v, depth + 1)
        elif isinstance(node, list):
            for item in node[:10]:
                if isinstance(item, (dict, list)):
                    _walk(item, depth + 1)

    _walk(obj)
    for key in priority:
        if key in found:
            return found[key]
    return None


def _get_rapidapi_ig_providers() -> list[dict[str, str]]:
    providers = list(DEFAULT_RAPIDAPI_IG_PROVIDERS)
    extra_raw = (os.environ.get("RAPIDAPI_IG_PROVIDERS") or "").strip()
    if extra_raw:
        try:
            extra = json.loads(extra_raw)
            if isinstance(extra, list):
                for item in extra:
                    if isinstance(item, dict) and item.get("host") and item.get("url_template"):
                        providers.append(
                            {
                                "host": str(item["host"]).strip(),
                                "url_template": str(item["url_template"]).strip(),
                            }
                        )
        except Exception:
            pass
    return providers


def fetch_instagram_avatar_via_rapidapi(username: str) -> tuple[bytes | None, str | None]:
    """Fetch Instagram profile picture via RapidAPI provider chain (works on Vercel + private accounts)."""
    api_key = (os.environ.get("RAPIDAPI_KEY") or "").strip()
    clean = (username or "").lower().strip().lstrip("@")
    if not api_key or not _IG_USERNAME_RE.fullmatch(clean):
        return None, None

    quoted = urllib.parse.quote(clean, safe="")
    for provider in _get_rapidapi_ig_providers():
        try:
            url = provider["url_template"].format(username=quoted)
            req = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/json",
                    "x-rapidapi-host": provider["host"],
                    "x-rapidapi-key": api_key,
                    "User-Agent": "SahilGG/1.0",
                },
            )
            raw_json = _urlopen_with_clock_fallback(req, timeout=7.0).decode("utf-8", errors="replace")
            parsed = json.loads(raw_json)
            img_url = _extract_avatar_url_from_json(parsed)
            if not img_url:
                continue
            raw, mime = _download_image_bytes(img_url, timeout=6.0)
            if raw and mime:
                return raw, mime
        except Exception:
            continue
    return None, None


def _date_bridge_has_real_avatar(base_url: str, username: str) -> bool:
    """Return True if date.sahil.gg already has a cached raster photo (not pixel SVG) for username."""
    clean = (username or "").lower().strip().lstrip("@")
    if not clean or not base_url:
        return False
    url = f"{base_url}/api/avatar/{urllib.parse.quote(clean, safe='')}/"
    req = urllib.request.Request(url, headers={"User-Agent": "SahilGG/1.0"}, method="HEAD")
    try:
        try:
            resp = urllib.request.urlopen(req, timeout=3.0)
        except (urllib.error.URLError, ssl.SSLError) as exc:
            reason = getattr(exc, "reason", exc)
            if "CERTIFICATE_VERIFY_FAILED" in f"{exc} {reason}" or isinstance(reason, ssl.SSLCertVerificationError):
                resp = urllib.request.urlopen(req, timeout=3.0, context=ssl._create_unverified_context())
            else:
                return False
        with resp:
            if getattr(resp, "status", 200) != 200:
                return False
            ct = str(resp.headers.get("Content-Type") or "").lower().split(";")[0].strip()
            return ct in {"image/jpeg", "image/png", "image/webp", "image/gif"}
    except Exception:
        return False


def fetch_instagram_public_avatar(username: str) -> tuple[bytes | None, str | None]:
    """Free best-effort lookup of a public Instagram profile's og:image preview bytes."""
    clean = (username or "").lower().strip().lstrip("@")
    if not _IG_USERNAME_RE.fullmatch(clean):
        return None, None

    user_agents = [
        "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)",
        "Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)",
    ]
    for ua in user_agents:
        try:
            req = urllib.request.Request(
                f"https://www.instagram.com/{clean}/",
                headers={
                    "User-Agent": ua,
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            html_txt = _urlopen_with_clock_fallback(req, timeout=4.5).decode("utf-8", errors="ignore")
            match = _OG_IMAGE_RE.search(html_txt)
            if not match:
                continue
            img_url = html_lib.unescape(match.group(1) or match.group(2) or "").strip()
            if not img_url.startswith(("https://", "http://")):
                continue
            if "static.cdninstagram.com" in img_url and "rsrc.php" in img_url:
                continue
            raw, mime = _download_image_bytes(img_url, timeout=4.5)
            if raw and mime:
                return raw, mime
        except Exception:
            continue
    return None, None


def render_pixel_avatar_svg(username: str) -> str:
    """Deterministic 16-bit symmetric pixel portrait matching Pixel Sahil & date.sahil.gg."""
    seed = hashlib.sha256((username or "guest").lower().encode("utf-8")).digest()
    palettes = [
        ("#1b201e", "#cf8652", "#e8e3d9", "#71847a"),
        ("#181c22", "#6bc6bb", "#e8e3d9", "#c9ae74"),
        ("#1d181b", "#d49a98", "#f0e7dc", "#8a6d7b"),
        ("#191e17", "#9eb77c", "#ece7d9", "#c47a4d"),
        ("#181b21", "#82b9bd", "#e8e3d9", "#b596d4"),
    ]
    bg, primary, highlight, accent = palettes[seed[0] % len(palettes)]
    rects = [f'<rect width="160" height="160" rx="22" fill="{bg}"/>']
    cell = 16
    offset = 16
    for y in range(8):
        for x in range(4):
            bit = (seed[(y * 4 + x) // 8 + 1] >> ((y * 4 + x) % 8)) & 1
            if not bit:
                continue
            color = primary
            if y in (1, 2) and x in (1, 2):
                color = highlight
            elif (x + y + seed[5]) % 5 == 0:
                color = accent
            px_l = offset + x * cell
            px_r = offset + (7 - x) * cell
            py = offset + y * cell
            rects.append(f'<rect x="{px_l}" y="{py}" width="{cell}" height="{cell}" fill="{color}"/>')
            if px_r != px_l:
                rects.append(f'<rect x="{px_r}" y="{py}" width="{cell}" height="{cell}" fill="{color}"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" '
        'viewBox="0 0 160 160" shape-rendering="crispEdges">'
        + "".join(rects)
        + "</svg>"
    )


def mint_date_invite_via_bridge(
    instagram_username: str,
    suggested_activity: str | None = None,
) -> dict[str, Any]:
    """Mint a real signed invite via date.sahil.gg bridge (or return clean local preview)."""
    clean = (instagram_username or "").lower().strip().lstrip("@")
    if not _IG_USERNAME_RE.fullmatch(clean):
        raise ValueError("Enter a valid Instagram username (letters, numbers, dots, underscores).")

    base_url = _normalize_base_url(os.environ.get("DATE_BRIDGE_URL"), DATE_BRIDGE_URL)

    # Step 0 (0 API credits): If date.sahil.gg already has a real raster avatar cached for
    # this handle (previous snapshot or manual override), skip RapidAPI completely.
    img_bytes: bytes | None = None
    img_mime: str | None = None
    cached_bridge_avatar_url = ""
    if DATE_BRIDGE_SECRET and _date_bridge_has_real_avatar(base_url, clean):
        cached_bridge_avatar_url = f"{base_url}/api/avatar/{urllib.parse.quote(clean, safe='')}/"
    else:
        img_bytes, img_mime = fetch_instagram_avatar_via_rapidapi(clean)
        if not img_bytes:
            img_bytes, img_mime = fetch_instagram_public_avatar(clean)

    avatar_data_url = (
        f"data:{img_mime};base64,{base64.b64encode(img_bytes).decode('ascii')}"
        if img_bytes and img_mime
        else ""
    )
    pixel_svg_b64 = base64.b64encode(render_pixel_avatar_svg(clean).encode("utf-8")).decode("ascii")
    pixel_data_url = f"data:image/svg+xml;base64,{pixel_svg_b64}"

    bridge_payload = {
        "target_username": clean,
        "source_note": (suggested_activity or "").strip()[:180],
    }
    if avatar_data_url:
        bridge_payload["avatar_image"] = avatar_data_url

    invite_url = f"{base_url}/?u={urllib.parse.quote(clean, safe='')}"
    avatar_preview_url = avatar_data_url or cached_bridge_avatar_url or pixel_data_url
    avatar_source = (
        "instagram_snapshot"
        if avatar_data_url
        else ("uploaded_snapshot" if cached_bridge_avatar_url else "pixel_fallback")
    )
    bridge_mode = "preview"

    bridge_endpoint = f"{base_url}/api/internal/clone-invite/"
    if DATE_BRIDGE_SECRET:
        try:
            req = urllib.request.Request(
                bridge_endpoint,
                data=json.dumps(bridge_payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "X-Clone-Bridge-Secret": DATE_BRIDGE_SECRET,
                },
                method="POST",
            )
            resp_bytes = _urlopen_with_clock_fallback(req, timeout=8.0)
            parsed = json.loads(resp_bytes.decode("utf-8", errors="replace"))
            if isinstance(parsed, dict) and parsed.get("invite_url"):
                raw_inv = str(parsed["invite_url"]).strip()
                if raw_inv.startswith(("http://", "https://")):
                    invite_url = raw_inv
                elif raw_inv.startswith("/"):
                    invite_url = f"{base_url}{raw_inv}"
                else:
                    invite_url = f"{base_url}/{raw_inv}"
                if parsed.get("avatar_url") and not avatar_data_url:
                    bridge_av = str(parsed["avatar_url"]).strip()
                    avatar_preview_url = (
                        bridge_av if bridge_av.startswith(("http://", "https://", "data:"))
                        else f"{base_url}/{bridge_av.lstrip('/')}"
                    )
                avatar_source = str(parsed.get("avatar_source") or avatar_source)
                bridge_mode = "live"
        except Exception:
            # Clean preview fallback if date.sahil.gg bridge isn't deployed / running locally yet
            bridge_mode = "preview"

    return {
        "status": "ready",
        "target_username": clean,
        "sahil_username": "gamablobyt",
        "sahil_avatar_url": resolve_photo_url("photos/me_main.jfif") or "",
        "avatar_preview_url": avatar_preview_url,
        "avatar_source": avatar_source,
        "invite_url": invite_url,
        "suggested_activity": (suggested_activity or "").strip(),
        "bridge_mode": bridge_mode,
    }


def create_date_invite(
    instagram_username: str | None = None,
    suggested_activity: str | None = None,
) -> dict[str, Any]:
    """GenUI Date Pass tool inspired by date.sahil.gg's holographic GachaDateTicket."""
    clean = (instagram_username or "").lower().strip().lstrip("@")
    activity = (suggested_activity or "").strip()
    sahil_avatar = resolve_photo_url("photos/me_main.jfif") or ""

    if not clean or not _IG_USERNAME_RE.fullmatch(clean):
        data = {
            "status": "needs_username",
            "target_username": "",
            "sahil_username": "gamablobyt",
            "sahil_avatar_url": sahil_avatar,
            "avatar_preview_url": "",
            "avatar_source": "pending",
            "invite_url": "",
            "suggested_activity": activity,
            "bridge_mode": "pending",
        }
        ctx = (
            "[DATE INVITE — date.sahil.gg]\n"
            "The UI is showing an interactive Date Pass card asking the visitor for their Instagram @username "
            "so Sahil's clone can mint a unique date.sahil.gg invite link.\n"
            + (f"Suggested vibe/activity from chat: {activity}\n" if activity else "")
            + "React playfully and ask them to drop their Instagram handle into the card above."
        )
        return {"card_type": "date_invite", "data": data, "context_text": ctx}

    data = mint_date_invite_via_bridge(clean, suggested_activity=activity)
    ctx = (
        "[DATE INVITE — date.sahil.gg]\n"
        f"Minted a unique holographic Date Pass for @{clean}!\n"
        f"Invite link: {data['invite_url']}\n"
        f"Avatar status: {data['avatar_source']} (real IG snapshot uploaded if public, else matching 16-bit pixel avatar).\n"
        + (f"Suggested activity: {activity}\n" if activity else "")
        + "The UI is showing their live Date Pass card with Copy Link and Open on date.sahil.gg buttons."
    )
    return {"card_type": "date_invite", "data": data, "context_text": ctx}


def inspect_pipeline() -> dict[str, Any]:
    """GenUI 2-Stage LoRA X-Ray card (enriched with live turn telemetry inside server.py)."""
    profile = load_profile()
    clone_proj = next(
        (p for p in profile.get("projects", []) if p.get("id") == "conversational-clone-portfolio"),
        {},
    )
    data = {
        "stage1": {
            "title": "Stage 1 · Base Router",
            "adapter_active": False,
            "model": "google/gemma-4-12B-it",
            "latency_ms": None,
            "raw_json": {"tools": [{"name": "inspect_pipeline", "args": {}}], "reaction": None},
        },
        "stage2": {
            "title": "Stage 2 · Sahil Voice LoRA",
            "adapter_active": True,
            "lora_rank": 16,
            "lora_alpha": 32,
            "quantization": "4-bit NF4 (BF16 compute)",
            "training_sessions": 4845,
            "grounded_pct": 7.93,
            "mask_parity": "100% exact Gemma 4 thought-channel parity",
        },
        "project_tagline": clone_proj.get("tagline", "2-Stage Generative UI AI Clone"),
        "tech_stack": _clean_str_list(clone_proj.get("tech_stack")),
    }
    ctx = (
        "[2-STAGE LORA ARCHITECTURE X-RAY]\n"
        "The UI is showing a live X-Ray card of how sahil.gg works under the hood:\n"
        "- Stage 1 disables the LoRA adapter (`model.disable_adapter()`) so un-finetuned Gemma 4 12B routes strict JSON tool calls + selective Instagram reactions.\n"
        "- Stage 2 re-enables Sahil's r=16 LoRA fine-tuned on ~4,845 2024+ Instagram DM sessions + 7.9% grounded portfolio data to reply in his real burst-texting voice.\n"
        "- Both stages share one single GPU model instance (4-bit NF4, ~9-10 GB VRAM on RTX 5070 Ti)."
    )
    return {"card_type": "xray", "data": data, "context_text": ctx}


def open_guestbook() -> dict[str, Any]:
    """Interactive SQLite Guestbook GenUI card."""
    entries = guestbook.list_entries(limit=12)
    total = guestbook.count_entries()
    data = {
        "entries": entries,
        "total_count": total,
        "vibes": ["vibing", "dev", "recruiter", "friend", "date"],
    }
    ctx = (
        "[SAHIL'S GUESTBOOK]\n"
        f"Total guestbook notes signed so far: {total}.\n"
        "The UI is showing an interactive Guestbook card where the visitor can leave a note with their name, "
        "optional @handle, and vibe tag (vibing / dev / recruiter / friend / date) saved to Sahil's SQLite database."
    )
    return {"card_type": "guestbook", "data": data, "context_text": ctx}


TURING_ROUNDS_PATH = PORTFOLIO_DIR / "turing_rounds.json"


def load_turing_rounds() -> list[dict[str, Any]]:
    """Load strictly curated, PG-13, zero-PII multi-turn Turing Test rounds (never reads eval_v2.jsonl)."""
    if not TURING_ROUNDS_PATH.is_file():
        return []
    try:
        raw = json.loads(TURING_ROUNDS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [
                r
                for r in raw
                if isinstance(r, dict)
                and (r.get("context_turns") or r.get("prompt_bubbles"))
                and r.get("real_reply")
            ]
    except Exception:
        pass
    return []


def compare_lora(prompt: str | None = None) -> dict[str, Any]:
    """Interactive Base Gemma 4 vs. Fine-Tuned Sahil LoRA side-by-side card."""
    presets = [
        "yo wyd",
        "bhai kya chal raha hai aajkal",
        "wanna watch a movie tonight?",
        "bro i'm so tired today",
    ]
    clean_prompt = (prompt or "").strip()[:200]
    data = {
        "initial_prompt": clean_prompt,
        "presets": presets,
    }
    ctx = (
        "[BASE GEMMA 4 VS SAHIL LORA SPLIT]\n"
        "The UI is showing an interactive side-by-side comparison card where the visitor can enter any message "
        "and watch un-finetuned Base Gemma 4 (`disable_adapter()`) vs Sahil's r=16 LoRA reply live on the same GPU."
    )
    return {"card_type": "lora_diff", "data": data, "context_text": ctx}


def ping_sahil(reason: str | None = None) -> dict[str, Any]:
    """Interactive 'Ping Real Sahil' escalation card (Telegram / Discord webhooks + SQLite log)."""
    clean_reason = (reason or "hello").strip().lower()
    if clean_reason not in guestbook.ALLOWED_PING_REASONS:
        clean_reason = "hello"
    has_webhooks = bool(
        (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))
        or os.environ.get("DISCORD_WEBHOOK_URL")
    )
    data = {
        "default_reason": clean_reason,
        "webhooks_configured": has_webhooks,
        "reasons": [
            {"id": "hiring", "label": "Hiring / Role"},
            {"id": "collab", "label": "Startup / Collab"},
            {"id": "hello", "label": "Just Saying Hi"},
            {"id": "date", "label": "Hangout / Date"},
        ],
    }
    ctx = (
        "[PING REAL SAHIL]\n"
        "The UI is showing a direct escalation card that sends a real-time ping to the real Sahil "
        "(logged to SQLite and forwarded to his Telegram/Discord when live) with optional chat summary."
    )
    return {"card_type": "ping_sahil", "data": data, "context_text": ctx}


def play_turing() -> dict[str, Any]:
    """Interactive Mini Turing Test card backed strictly by curated safe turing_rounds.json."""
    rounds = load_turing_rounds()
    data = {
        "total_rounds": len(rounds),
        "rounds_per_game": min(3, len(rounds)) if rounds else 0,
    }
    ctx = (
        "[MINI TURING TEST — SPOT THE REAL SAHIL]\n"
        f"The UI is showing an interactive 3-round Turing Test game drawing from {len(rounds)} hand-curated PG-13 "
        "real Sahil DM replies paired blind (Option A vs Option B) against live replies from Sahil's Gemma 4 LoRA."
    )
    return {"card_type": "turing_test", "data": data, "context_text": ctx}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_bio": get_bio,
    "get_projects": get_projects,
    "get_experience": get_experience,
    "get_photos": get_photos,
    "get_vibe": get_vibe,
    "get_contact": get_contact,
    "create_date_invite": create_date_invite,
    "inspect_pipeline": inspect_pipeline,
    "open_guestbook": open_guestbook,
    "compare_lora": compare_lora,
    "ping_sahil": ping_sahil,
    "play_turing": play_turing,
}


def execute_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Safely invoke a registered tool, filtering unexpected kwargs."""
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return None
    safe_args = args if isinstance(args, dict) else {}

    if name == "get_projects":
        featured = bool(safe_args.get("featured_only", False))
        query = safe_args.get("query")
        query_str = str(query).strip() if query is not None else None
        return get_projects(featured_only=featured, query=query_str or None)
    if name == "get_photos":
        cat = safe_args.get("category")
        cat_str = str(cat).strip() if cat is not None else None
        return get_photos(category=cat_str or None)
    if name == "get_vibe":
        sec = safe_args.get("section")
        sec_str = str(sec).strip() if sec is not None else None
        return get_vibe(section=sec_str or None)
    if name == "create_date_invite":
        uname = safe_args.get("instagram_username")
        act = safe_args.get("suggested_activity")
        return create_date_invite(
            instagram_username=str(uname).strip() if uname is not None else None,
            suggested_activity=str(act).strip() if act is not None else None,
        )
    if name == "compare_lora":
        pr = safe_args.get("prompt")
        return compare_lora(prompt=str(pr).strip() if pr is not None else None)
    if name == "ping_sahil":
        rs = safe_args.get("reason")
        return ping_sahil(reason=str(rs).strip() if rs is not None else None)
    return fn()


def get_app_config(mode: str = "gpu") -> dict[str, Any]:
    """Return initial frontend configuration for `GET /api/config`."""
    profile = load_profile()
    bio_res = get_bio()
    contact_res = get_contact()
    photos_res = get_photos()
    vibe = profile.get("vibe", {})
    currently_into = vibe.get("currently_into", {})
    premade = profile.get("premade_prompts", [])
    return {
        "bio": bio_res["data"],
        "avatar_url": bio_res["data"].get("avatar_url"),
        "contact": {
            "instagram": contact_res["data"].get("instagram", ""),
            "twitter_x": contact_res["data"].get("twitter_x", ""),
            "github": contact_res["data"].get("github", ""),
            "linkedin": contact_res["data"].get("linkedin", ""),
            "email": contact_res["data"].get("email", ""),
        },
        "counts": {
            "projects": len(profile.get("projects", [])),
            "experience": len(profile.get("experience", [])),
            "photos": len(photos_res["data"].get("photos", [])),
            "shows": len(_clean_str_list(currently_into.get("shows_or_movies"))),
            "games": len(_clean_str_list(currently_into.get("games"))),
            "music": len(_clean_str_list(currently_into.get("music"))),
            "fun_facts": len(_clean_str_list(vibe.get("fun_facts"))),
            "guestbook": guestbook.count_entries(),
        },
        "premade_prompts": premade,
        "mode": mode,
    }
