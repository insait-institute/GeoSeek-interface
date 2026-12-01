"""Transform layer base types.

Transforms operate on a :class:`RasterStack` (named bands sharing one grid).
Each transform declares a :class:`Phase` so the builder can validate ordering:
masking and radiometric scaling must run on native pixels (``PRE_WARP``); the
single :class:`Warp` reprojects to the target grid (``WARP``); stretch/colorize
run afterwards (``POST_WARP``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Optional, Tuple

import numpy as np

from ..core.types import Provenance, TargetGrid


class Phase(IntEnum):
    PRE_WARP = 0
    WARP = 1
    POST_WARP = 2


@dataclass
class RasterStack:
    """Named bands sharing a CRS + affine transform.

    Each band array is 2-D ``(H, W)``. ``masks`` holds optional per-band boolean
    validity masks (True = valid). Before warp the grid is the asset's native
    grid; after warp it is the target grid.
    """

    bands: Dict[str, np.ndarray]
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    masks: Dict[str, np.ndarray] = field(default_factory=dict)
    nodata: Dict[str, float] = field(default_factory=dict)
    # (H, W) True where the scene has data at all, set by a reader that can tell a hole
    # inside the scene (NaN on a steep slope, radar shadow) from the scene's edge. None:
    # every masked pixel is outside the scene. Compositing fills from other scenes only
    # what lies outside it.
    footprint: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, int]:
        arr = next(iter(self.bands.values()))
        return arr.shape[-2], arr.shape[-1]

    def band_names(self):
        return list(self.bands.keys())


@dataclass
class TransformContext:
    """Ambient state passed through the transform chain."""

    target_grid: TargetGrid
    provenance: Provenance
    resampling: str = "bilinear"
    options: Dict[str, object] = field(default_factory=dict)


class Transform(ABC):
    phase: Phase = Phase.PRE_WARP

    @abstractmethod
    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        ...

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(phase={self.phase.name})"


class Identity(Transform):
    """No-op (used by passthrough paths)."""

    phase = Phase.PRE_WARP

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        return stack


def validate_transform_order(transforms) -> None:
    """Ensure phases are non-decreasing and at most one WARP is present."""
    from ..core.errors import Misconfigured

    last = -1
    n_warp = 0
    for t in transforms:
        if int(t.phase) < last:
            raise Misconfigured(
                f"transform {t!r} in phase {t.phase.name} follows a later phase"
            )
        last = int(t.phase)
        if t.phase == Phase.WARP:
            n_warp += 1
    if n_warp > 1:
        raise Misconfigured("a pipeline may contain at most one WARP transform")
