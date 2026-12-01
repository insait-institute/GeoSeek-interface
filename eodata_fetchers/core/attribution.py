"""Opt-in on-image attribution, for presentation (demo video, slides).

The fetched image is never stamped: a VLM must not see a credit line it could
read off the pixels, and the cache holds clean data. Attribution lives as text
in :class:`~eodata_fetchers.core.types.Provenance`; this
module only *renders* it onto a copy when asked, via
``FetchResult.attributed()``, the modality
callables' ``attribution=True``, or ``FetcherContext(attribution=True)``.
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from PIL import Image, ImageDraw, ImageFont

POSITIONS = ("bottom-right", "bottom-left", "top-right", "top-left")

_MIN_FONT = 9


def _dates_text(datetimes: Iterable) -> str:
    days = sorted({d.date().isoformat() for d in datetimes if d is not None})
    if not days:
        return ""
    if len(days) <= 3:
        return ", ".join(days)
    return f"{days[0]} – {days[-1]}"


def provenance_text(provenance) -> str:
    """The credit line for a raster result: attribution, then acquisition date(s)."""
    parts = [provenance.attribution.strip()] if provenance.attribution else []
    dates = _dates_text(provenance.datetimes)
    if dates:
        parts.append(dates)
    return " · ".join(p for p in parts if p)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1: bitmap font, fixed size
        return ImageFont.load_default()


def _text_w(draw, text, font) -> int:
    l, _, r, _ = draw.textbbox((0, 0), text, font=font)
    return r - l


def _wrap(draw, text: str, font, max_w: int) -> List[str]:
    lines, cur = [], ""
    for word in text.split(" "):
        cand = f"{cur} {word}" if cur else word
        if cur and _text_w(draw, cand, font) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def stamp(img: Image.Image, text: str, *, position: str = "bottom-right",
          font_size: Optional[int] = None, opacity: float = 0.55) -> Image.Image:
    """Return a copy of ``img`` with ``text`` on a semi-transparent strip.

    The font scales with the image (about 1/45 of its width) and shrinks, then
    wraps, until the text fits. Empty ``text`` returns an unmodified copy.
    """
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {POSITIONS}, got {position!r}")
    out = img.convert("RGB")           # always a new image
    if not text:
        return out
    w, h = out.size
    pad = max(2, w // 200)
    max_w = w - 4 * pad
    size = font_size or max(_MIN_FONT, min(32, round(w / 45)))

    probe = ImageDraw.Draw(out)
    font = _font(size)
    while _text_w(probe, text, font) > max_w and size > _MIN_FONT:
        size -= 1
        font = _font(size)
    lines = _wrap(probe, text, font, max_w)

    boxes = [probe.textbbox((0, 0), ln, font=font) for ln in lines]
    line_h = max(b[3] for b in boxes) + pad // 2
    block_w = max(b[2] - b[0] for b in boxes) + 2 * pad
    block_h = line_h * len(lines) + 2 * pad
    x0 = w - block_w if position.endswith("right") else 0
    y0 = h - block_h if position.startswith("bottom") else 0

    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([x0, y0, x0 + block_w, y0 + block_h],
                   fill=(0, 0, 0, int(255 * opacity)))
    for i, ln in enumerate(lines):
        draw.text((x0 + pad - boxes[i][0], y0 + pad + i * line_h), ln,
                  font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")
