"""IO layer base type.

A :class:`Reader` turns an :class:`AssetRef` into a native-grid
:class:`RasterStack` covering the requested AOI, using the block cache to
minimize download requests. Overview/window selection is the reader's job.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from ..core.types import AssetRef, TargetGrid
from ..transforms.base import RasterStack

Cell = Tuple[int, int]


@dataclass
class ReadGroup:
    """The block-cache cells one read of an asset touches at one overview: what the
    batch planner (``core.planner``) counts and later downloads.

    ``band`` is the block-cache band key: a band name, or one key for several
    bands read together from one multi-band file (``"@R+G+B"``); ``count`` is
    how many bands a cell holds. ``fetch`` is the reader's one gated, batched
    windowed read for the cells.
    """
    asset: AssetRef
    band: str
    decim: int
    ov_size: Tuple[int, int]          # (width, height) of the overview
    dtype: str
    count: int
    cell_px: int
    cells: List[Cell]
    fetch: Callable


class Reader(ABC):
    # Readers that implement plan_cells / missing / warm (block-cache backed)
    # set this; the batch planner lists the others as unplanned.
    plannable: bool = False

    @abstractmethod
    def read(
        self,
        asset: AssetRef,
        bands: List[str],
        target_grid: TargetGrid,
        provenance,
        *,
        exact_grid: bool = False,
    ) -> RasterStack:
        """Read the AOI defined by ``target_grid`` for ``bands``.

        Returns a :class:`RasterStack` in the asset's *native* grid (the Warp
        transform reprojects it to ``target_grid`` later). ``provenance`` is
        updated with cache stats and resample notes.

        ``exact_grid`` forbids snapping the window onto the source pixel grid,
        so the output lands on exactly ``target_grid`` at the cost of one
        resample. Readers with no snap to suppress (tiles) ignore it.
        """
        ...

    # -- batch planning (optional) ----------------------------------------- #
    def plan_cells(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid, *,
                   exact_grid: bool = False) -> List[ReadGroup]:
        """The cells :meth:`read` would use for these arguments, without reading
        pixels (headers only). Raises ``NoCoverage`` if the read misses the asset."""
        raise NotImplementedError(f"{type(self).__name__} does not plan reads")

    def missing(self, group: ReadGroup, cells: Sequence[Cell]) -> List[Cell]:
        """The ``cells`` of ``group`` not in the cache (no payload is read)."""
        raise NotImplementedError(f"{type(self).__name__} does not plan reads")

    def warm(self, group: ReadGroup, cells: Sequence[Cell], stats: Optional[dict] = None) -> None:
        """Fetch the missing ones of ``cells`` into the cache in one batched read."""
        raise NotImplementedError(f"{type(self).__name__} does not plan reads")
