"""
Quick validator for portfolio_data/profile.json.

Run after filling out profile.json to check:
1. Valid JSON syntax (catches missing commas / trailing commas / unescaped quotes)
2. Required sections exist
3. Any referenced local photo files actually exist in portfolio_data/photos/

Usage:
    python project_hmm/portfolio_data/validate_profile.py
"""

from __future__ import annotations

import json
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILE_PATH = os.path.join(BASE_DIR, "profile.json")
REQUIRED_SECTIONS = ["bio", "contact", "projects", "experience", "education", "skills", "photos", "vibe", "premade_prompts"]


def main() -> None:
    try:
        with open(PROFILE_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as e:
        print(f"JSON syntax error in profile.json (line {e.lineno}, col {e.colno}): {e.msg}")
        raise SystemExit(1)

    missing_sections = [s for s in REQUIRED_SECTIONS if s not in data]
    if missing_sections:
        print(f"Warning: Missing top-level sections: {missing_sections}")

    # Check local image paths
    missing_images: list[str] = []
    image_refs: list[tuple[str, str]] = []

    avatar = data.get("bio", {}).get("avatar_photo", "")
    if avatar:
        image_refs.append(("bio.avatar_photo", avatar))
    for p in data.get("projects", []):
        if p.get("image"):
            image_refs.append((f"projects[{p.get('id', '?')}].image", p["image"]))
    for ph in data.get("photos", []):
        if ph.get("file"):
            image_refs.append((f"photos[{ph.get('id', '?')}].file", ph["file"]))

    for field, rel_path in image_refs:
        if rel_path.startswith(("http://", "https://")):
            continue
        full = os.path.join(BASE_DIR, rel_path)
        if not os.path.isfile(full):
            missing_images.append(f"  - {field}: {rel_path}")

    print("=== profile.json Validation ===")
    print("JSON syntax:      OK")
    print(f"Projects listed:  {len(data.get('projects', []))}")
    print(f"Experience items: {len(data.get('experience', []))}")
    print(f"Photos listed:    {len(data.get('photos', []))}")
    print(f"Premade prompts:  {len(data.get('premade_prompts', []))}")

    if missing_images:
        print("\nReferenced local images not found yet (drop them in portfolio_data/photos/ or clear the field):")
        for item in missing_images:
            print(item)
    else:
        print("\nAll referenced images found!")


if __name__ == "__main__":
    main()
