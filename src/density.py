"""Target probability density construction from rasterized text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


@dataclass
class TargetDensity:
    """2D unnormalized target density and extracted contour polygons."""

    text: str
    width: int
    height: int
    density: np.ndarray  # shape (height, width), float64
    mask: np.ndarray  # shape (height, width), float64 in {0, 1}
    contours: list[list[tuple[float, float]]]  # list of (x, y) polylines


def _find_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [font_path] if font_path else []
    candidates.extend(FONT_CANDIDATES)
    for path in candidates:
        if path and Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _measure_spaced_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    letter_spacing: float,
) -> tuple[float, float]:
    """Return (total_width, max_height) for text rendered with extra letter spacing."""
    if not text:
        return 0.0, 0.0
    total_w = 0.0
    max_h = 0.0
    for i, ch in enumerate(text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        total_w += w
        if i < len(text) - 1:
            total_w += letter_spacing
        if h > max_h:
            max_h = h
    return total_w, max_h


def rasterize_text_mask(
    text: str,
    width: int,
    height: int,
    font_path: str | None = None,
    letter_spacing_ratio: float = 0.14,
) -> np.ndarray:
    """Rasterize bold text centered in a (height, width) binary mask."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    target_w = width * 0.80
    target_h = height * 0.56

    # Binary search for the largest font size that fits within target_w x target_h
    lo, hi = 12, int(height * 0.9)
    best_size = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        font = _find_font(font_path, mid)
        spacing = mid * letter_spacing_ratio
        tw, th = _measure_spaced_text(draw, text, font, spacing)
        if tw <= target_w and th <= target_h:
            best_size = mid
            lo = mid + 1
        else:
            hi = mid - 1

    font = _find_font(font_path, best_size)
    spacing = best_size * letter_spacing_ratio

    # Compute exact glyph bounding boxes for crisp vertical & horizontal centering
    glyphs: list[tuple[str, tuple[int, int, int, int]]] = []
    total_w = 0.0
    min_top = 10**9
    max_bottom = -(10**9)
    for i, ch in enumerate(text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        glyphs.append((ch, bbox))
        total_w += bbox[2] - bbox[0]
        if i < len(text) - 1:
            total_w += spacing
        min_top = min(min_top, bbox[1])
        max_bottom = max(max_bottom, bbox[3])

    text_h = max_bottom - min_top
    cursor_x = (width - total_w) / 2.0
    # Slight downward shift so top-right HUD has breathing room
    baseline_y = (height - text_h) / 2.0 - min_top + height * 0.03

    for ch, bbox in glyphs:
        draw.text((cursor_x - bbox[0], baseline_y), ch, fill=255, font=font)
        cursor_x += (bbox[2] - bbox[0]) + spacing

    arr = np.asarray(img, dtype=np.float64) / 255.0
    return (arr > 0.5).astype(np.float64)


def build_target_density(
    text: str,
    width: int = 860,
    height: int = 330,
    sigma_core: float = 2.5,
    sigma_halo: float = 22.0,
    halo_weight: float = 0.16,
    epsilon: float = 6e-4,
    font_path: str | None = None,
) -> TargetDensity:
    """Build two-tier smoothed density and extract contour lines."""
    mask = rasterize_text_mask(text, width=width, height=height, font_path=font_path)
    core = gaussian_filter(mask, sigma=sigma_core, mode="constant", cval=0.0)
    halo = gaussian_filter(mask, sigma=sigma_halo, mode="constant", cval=0.0)
    density = 1.0 * core + halo_weight * halo + epsilon

    # Extract subtle contour lines at a few density levels
    max_d = float(density.max())
    contours: list[list[tuple[float, float]]] = []
    for frac in (0.045, 0.25, 0.65):
        level = frac * max_d
        raw_contours = find_contours(density, level=level)
        for c in raw_contours:
            if len(c) < 8:
                continue
            # Subsample points to keep SVG lightweight while staying smooth
            step = max(1, len(c) // 90)
            pts = [(float(c[i, 1]), float(c[i, 0])) for i in range(0, len(c), step)]
            if len(pts) >= 3:
                contours.append(pts)

    return TargetDensity(
        text=text,
        width=width,
        height=height,
        density=density,
        mask=mask,
        contours=contours,
    )
