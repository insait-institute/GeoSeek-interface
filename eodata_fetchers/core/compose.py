"""Compose two results of the same request: a map overlay over imagery."""
from __future__ import annotations

from typing import Tuple, Union

import numpy as np
from PIL import Image

from .types import FetchResult

ImageLike = Union[Image.Image, FetchResult]


def _image(x: ImageLike) -> Image.Image:
    return x.image if isinstance(x, FetchResult) else x


def overlay(base: ImageLike, over: ImageLike, *, opacity: float = 0.6,
            background: Tuple[int, int, int] = (255, 255, 255), tol: int = 12) -> Image.Image:
    """Blend the drawn pixels of ``over`` (anything not ``background``) onto ``base``.

    Both must come from the same request (same lat/lon/radius/size|gsd/crs), so
    they share a grid; given two :class:`FetchResult`\\s that is checked, given
    two images only the size is. Returns a new RGB image; neither input changes.
    """
    if isinstance(base, FetchResult) and isinstance(over, FetchResult):
        gb, go = base.grid, over.grid
        if (gb.crs, gb.width, gb.height) != (go.crs, go.width, go.height) or not np.allclose(
                gb.transform, go.transform, atol=1e-6 * max(1.0, abs(gb.transform[0]))):
            raise ValueError("overlay: results are on different grids; fetch both "
                             "with the same lat/lon/radius_m/size|gsd/crs")
    b = np.asarray(_image(base).convert("RGB")).astype(np.float32)
    o = np.asarray(_image(over).convert("RGB")).astype(np.float32)
    if b.shape != o.shape:
        raise ValueError(f"overlay: sizes differ {b.shape[:2]} vs {o.shape[:2]}")
    # Anti-aliased edges fade towards the background: weight by distance from it.
    dist = np.abs(o - np.asarray(background, dtype=np.float32)).max(axis=-1)
    w = np.clip((dist - tol) / 64.0, 0.0, 1.0)[..., None] * float(opacity)
    return Image.fromarray(np.clip(b * (1 - w) + o * w, 0, 255).astype(np.uint8), mode="RGB")
