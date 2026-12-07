"""
Generate high-likeness, crisp pixel-art talking sprites of Sahil directly from `me_main.jfif`.

Produces 4 transparent-background pixel-art sprites (NO CRT bezel / scanlines):
- `static/pixel_sahil_closed.png` (idle)
- `static/pixel_sahil_half.png`   (mid-syllable talking jaw)
- `static/pixel_sahil_open.png`   (wide talking jaw — Community-style mouth drop)
- `static/pixel_sahil_blink.png`  (idle eye blink)

Plus a 4-up `static/_pixel_sahil_preview.png` contact sheet for quick visual inspection.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage


WEBAPP_DIR = Path(__file__).resolve().parent
PHOTO_PATH = WEBAPP_DIR.parent / "portfolio_data" / "photos" / "me_main.jfif"
STATIC_DIR = WEBAPP_DIR / "static"

GRID_SIZE = 64       # Crisp 64x64 pixel-art grid (enough detail for messy hair + glasses + real likeness!)
EXPORT_SCALE = 4     # Save 256x256 nearest-neighbor PNGs so every pixel block is razor-sharp


def remove_bathroom_background(rgb: np.ndarray) -> np.ndarray:
    """Return boolean foreground mask removing yellow/green tiles & bright silver shower rails."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Yellow / olive-green bathroom tiles:
    is_green_tile = (g >= r - 10) & (g - b > 14) & (luma > 70)
    is_yellow_tile = (r > 130) & (g > 120) & (g - b > 22) & ((r - g) < 44)
    # 2. Bright/medium chrome shower pole & glass rail reflections (neutral/cool-gray bright metal)
    is_metal_pole = (luma > 105) & (np.abs(r - g) < 22) & (np.abs(g - b) < 28) & (r - b < 24)
    # 3. Any muted greenish-yellow shadow on the tiles
    is_tile_shadow = (g > b + 10) & (r - g < 18) & (luma > 60)

    bg_candidate = is_green_tile | is_yellow_tile | is_metal_pole | is_tile_shadow

    # Flood-fill from ALL outer borders (top, left, right, AND bottom-left metal rail & bottom-right)
    seed = np.zeros((h, w), dtype=bool)
    seed[0, :] = bg_candidate[0, :]
    seed[:, 0] = bg_candidate[:, 0]
    seed[:, -1] = bg_candidate[:, -1]
    seed[-1, : int(w * 0.36)] = bg_candidate[-1, : int(w * 0.36)]
    seed[-1, int(w * 0.72) :] = bg_candidate[-1, int(w * 0.72) :]

    # Grow connected background region from border seeds
    bg_mask = ndimage.binary_propagation(seed, mask=bg_candidate, structure=np.ones((3, 3)))

    fg = ~bg_mask
    fg = ndimage.binary_fill_holes(fg)

    # Keep only the main connected foreground (Sahil)
    labeled, num = ndimage.label(fg)
    if num > 1:
        sizes = ndimage.sum(fg, labeled, range(1, num + 1))
        main_label = int(np.argmax(sizes)) + 1
        fg = labeled == main_label

    # Clean stray pole nibs at top & left while keeping hair volume lush
    fg = ndimage.binary_opening(fg, iterations=7)
    fg = ndimage.binary_closing(fg, iterations=4)
    fg = ndimage.binary_fill_holes(fg)
    fg = ndimage.binary_erosion(fg, iterations=2)
    return fg


def pixelize_portrait(rgba_crop: Image.Image, grid: int = GRID_SIZE) -> np.ndarray:
    """Convert RGBA bust cutout into clean, quantized pixel-art RGBA array (grid x grid)."""
    # Enhance contrast & saturation slightly so pixel art pops cleanly on dark UI
    rgb_part = rgba_crop.convert("RGB")
    alpha_part = rgba_crop.getchannel("A")

    rgb_part = ImageEnhance.Contrast(rgb_part).enhance(1.14)
    rgb_part = ImageEnhance.Color(rgb_part).enhance(1.16)
    rgb_part = ImageEnhance.Sharpness(rgb_part).enhance(1.25)

    # Downsample RGB with Lanczos for faithful color averaging, alpha with bilinear + hard threshold
    small_rgb = rgb_part.resize((grid, grid), Image.Resampling.LANCZOS)
    small_alpha = alpha_part.resize((grid, grid), Image.Resampling.BILINEAR)
    alpha_arr = (np.array(small_alpha) >= 135).astype(np.uint8) * 255

    # Quantize foreground colors cleanly into a tight 28-color pixel-art palette (NO dithering!)
    rgb_arr = np.array(small_rgb)
    # Replace transparent pixels with a neutral dark tone before quantization so palette isn't wasted on bg
    tmp = rgb_arr.copy()
    tmp[alpha_arr == 0] = [14, 15, 18]
    quantized = Image.fromarray(tmp, mode="RGB").quantize(
        colors=28, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    ).convert("RGB")
    q_arr = np.array(quantized)

    out = np.zeros((grid, grid, 4), dtype=np.uint8)
    out[:, :, :3] = q_arr
    out[:, :, 3] = alpha_arr

    # Add crisp 1px dark silhouette outline around the character (classic high-craft pixel art touch)
    fg_bool = alpha_arr > 0
    dilated = ndimage.binary_dilation(fg_bool, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    outline = dilated & (~fg_bool)
    out[outline] = [16, 18, 24, 255]

    return out


def make_jaw_open_frame(base: np.ndarray, drop_px: int) -> np.ndarray:
    """Create a Community-style pixel talking frame by dropping Sahil's lower jaw & chin down."""
    h, w, _ = base.shape
    frame = base.copy()

    # In the 64x64 bust crop (x: 130..1070, y: 60..1000 -> 940x940):
    # - Sahil's lips sit at y = 44..45, x = 35..47
    # - His chin bottom sits around y = 52..54, followed by neck/collar down to y = 63
    mouth_y = 45
    jaw_x0, jaw_x1 = 33, 49
    chin_y1 = 54

    # 1. Capture the lower jaw & chin block (lower lip down to chin)
    jaw_block = base[mouth_y:chin_y1, jaw_x0:jaw_x1].copy()

    # 2. Carve the open retro pixel mouth cavity right across his lips (x = 36..46)
    cavity_top = mouth_y - 1
    cavity_bot = min(h - 1, mouth_y + drop_px)
    mouth_cx = 41.2
    mouth_rx = 4.6

    for y in range(cavity_top, cavity_bot + 1):
        for x in range(jaw_x0, jaw_x1):
            if base[y, x, 3] == 0:
                continue
            dx = abs(x - mouth_cx)
            edge_trim = 0.8 if (y == cavity_top or y == cavity_bot) else 0.0
            if dx <= mouth_rx - edge_trim:
                if y == cavity_top and dx <= mouth_rx - 1.8:
                    # Subtle top teeth highlight
                    frame[y, x] = [224, 208, 196, 255]
                elif y >= cavity_bot - 1 and drop_px >= 3 and dx <= 2.4:
                    # Tongue pixel accent on wide open frame
                    frame[y, x] = [174, 62, 68, 255]
                else:
                    # Deep dark-crimson pixel mouth cavity
                    frame[y, x] = [56, 14, 20, 255]

    # 3. Stamp the shifted lower jaw & chin downward by `drop_px`
    for dy in range(jaw_block.shape[0]):
        dst_y = mouth_y + drop_px + dy
        if dst_y >= h:
            break
        for dx in range(jaw_block.shape[1]):
            px = jaw_block[dy, dx]
            if px[3] > 0:
                dst_x = jaw_x0 + dx
                frame[dst_y, dst_x] = px

    return frame


def make_blink_frame(base: np.ndarray) -> np.ndarray:
    """Create a subtle eye-blink frame strictly inside Sahil's glasses lenses."""
    frame = base.copy()
    skin_tone = np.array([186, 134, 106, 255], dtype=np.uint8)
    lid_line = np.array([46, 30, 24, 255], dtype=np.uint8)

    # In the 940x940 crop -> 64x64 grid:
    # Left lens eye interior: x = 28..35, y = 30..32
    # Right lens eye interior: x = 42..47, y = 29..31
    for (x0, x1, y_mid) in [(29, 36, 31), (42, 48, 30)]:
        for y in range(y_mid - 1, y_mid + 2):
            for x in range(x0, x1):
                if frame[y, x, 3] == 0:
                    continue
                if y == y_mid:
                    frame[y, x] = lid_line
                else:
                    frame[y, x] = skin_tone
    return frame


def save_upscaled(arr: np.ndarray, path: Path, scale: int = EXPORT_SCALE) -> None:
    im = Image.fromarray(arr, mode="RGBA")
    big = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.NEAREST)
    big.save(path)


def main() -> None:
    if not PHOTO_PATH.is_file():
        raise FileNotFoundError(f"Source photo not found: {PHOTO_PATH}")

    im = Image.open(PHOTO_PATH).convert("RGB")
    # Crop squarely around Sahil's head, messy hair, neck, and dark mandarin collar
    # Original is 1152 x 1536; crop box (130, 60, 1070, 1000) -> 940 x 940 bust portrait
    crop = im.crop((130, 60, 1070, 1000))
    rgb = np.array(crop)

    fg_mask = remove_bathroom_background(rgb)
    rgba = np.dstack([rgb, (fg_mask.astype(np.uint8) * 255)])
    rgba_im = Image.fromarray(rgba, mode="RGBA")

    closed = pixelize_portrait(rgba_im, GRID_SIZE)
    half = make_jaw_open_frame(closed, drop_px=2)
    opened = make_jaw_open_frame(closed, drop_px=4)
    blink = make_blink_frame(closed)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    save_upscaled(closed, STATIC_DIR / "pixel_sahil_closed.png")
    save_upscaled(half, STATIC_DIR / "pixel_sahil_half.png")
    save_upscaled(opened, STATIC_DIR / "pixel_sahil_open.png")
    save_upscaled(blink, STATIC_DIR / "pixel_sahil_blink.png")

    # Save a dark-background 4-up contact sheet so we can visually inspect all 4 frames!
    pad = 12
    sz = GRID_SIZE * EXPORT_SCALE
    sheet = Image.new("RGBA", (sz * 4 + pad * 5, sz + pad * 2), (10, 11, 13, 255))
    for i, frame in enumerate([closed, half, opened, blink]):
        f_im = Image.fromarray(frame, mode="RGBA").resize((sz, sz), Image.Resampling.NEAREST)
        sheet.alpha_composite(f_im, (pad + i * (sz + pad), pad))
    sheet.save(STATIC_DIR / "_pixel_sahil_preview.png")
    print("Generated 4 Pixel Sahil sprites + _pixel_sahil_preview.png in", STATIC_DIR)


if __name__ == "__main__":
    main()
