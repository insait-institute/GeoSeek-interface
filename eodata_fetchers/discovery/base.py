"""Discovery layer base types.

A :class:`Discovery` turns a geographic+temporal query into concrete, fetchable
:class:`AssetRef` objects. Scene ranking/rejection (coverage, cloud, recency)
lives here so "no analysis-ready image" is decidable *before* any download.
"""
from __future__ import annotations

import datetime as _dt
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..core.types import AssetRef, TimeSpec, provider_of


@dataclass(frozen=True)
class DiscoveryQuery:
    """A discovery query in geographic coordinates (EPSG:4326)."""

    bbox: Tuple[float, float, float, float]   # (west, south, east, north)
    time: TimeSpec = None
    max_cloud: Optional[float] = None         # percent, if applicable
    require_coverage: float = 0.0             # min fraction of AOI covered
    limit: int = 50


class Discovery(ABC):
    """Base class for all discovery implementations."""

    source_id: str = "unknown"
    _provider: Optional[str] = None

    @property
    def provider(self) -> str:
        """Whose service this source uses: the key of its host policies
        (``"<provider>"`` for searches, ``"<provider>:cog"`` for pixel reads) and
        of its block-cache cell sizes. Set it in the factory when the source id's
        prefix is not the provider; refs carry it (``AssetRef.provider``)."""
        return self._provider or provider_of(self.source_id)

    @provider.setter
    def provider(self, value: Optional[str]) -> None:
        self._provider = value

    @abstractmethod
    def discover(self, query: DiscoveryQuery) -> List[AssetRef]:
        """Return candidate assets, best-first (ranked and filtered)."""
        ...

    # -- inventory hook (core.inventory) ------------------------------------ #
    def batch_key(self, query: DiscoveryQuery) -> Optional[tuple]:
        """Discoveries returning the same key for their queries are listed by one
        batched catalogue search (a STAC endpoint, one AOI and window). ``None``:
        listed alone, by :meth:`inventory`."""
        return None

    def inventory(self, query: DiscoveryQuery) -> List[AssetRef]:
        """Every scene over ``query.bbox`` within the ``query.time`` window (no
        cloud ceiling). Default: :meth:`discover`."""
        return self.discover(query)


def scene_cloud(asset: AssetRef) -> Optional[float]:
    """A scene's catalogue cloud cover in percent, or None when the catalogue gives none."""
    c = asset.props.get("eo:cloud_cover", asset.props.get("cloud_cover"))
    return None if c is None else float(c)


def coverage_share(footprint, aoi) -> float:
    """Fraction of ``aoi`` covered by ``footprint`` (both WGS84). 0 when unknown or malformed.

    Degrees, not metres: it only ever compares scenes over one AOI, so the projection cancels.
    """
    if footprint is None:
        return 0.0
    try:
        return footprint.intersection(aoi).area / aoi.area
    except Exception:  # noqa: BLE001 - a malformed footprint must not sink the fetch
        return 0.0


# How to order candidate scenes once cloud filtering has been applied.
LEAST_CLOUD = "least_cloud"   # clearest first, most recent as tiebreak
LATEST = "latest"             # most recent first, clearest as tiebreak


def rank_best_scene(
    assets: List[AssetRef],
    *,
    max_cloud: Optional[float] = None,
    strategy: str = LEAST_CLOUD,
) -> List[AssetRef]:
    """Filter by cloud cover and order best-first under ``strategy``.

    The two strategies answer different questions, and the caller knows which
    was asked:

    * ``LEAST_CLOUD`` — "the best scene in this window". Used for an explicit
      ``time`` (instant or range), where the user has already pinned *when*.
    * ``LATEST`` — "the current picture". Used for ``time=None``, where sorting
      by cloud first would happily return a clear scene from years ago and call
      it the latest available.
    """
    if strategy not in (LEAST_CLOUD, LATEST):
        raise ValueError(f"unknown ranking strategy {strategy!r}")

    def cloud(a: AssetRef) -> float:
        c = scene_cloud(a)
        return 0.0 if c is None else c

    kept = [a for a in assets if max_cloud is None or cloud(a) <= max_cloud]

    def epoch(a: AssetRef) -> float:
        d = a.datetime
        if d is None:
            return float("-inf")   # undated sorts oldest
        if d.tzinfo is None:
            d = d.replace(tzinfo=_dt.timezone.utc)
        return d.timestamp()

    if strategy == LATEST:
        kept.sort(key=lambda a: (-epoch(a), cloud(a)))
    else:
        kept.sort(key=lambda a: (cloud(a), -epoch(a)))
    return kept


def strategy_for(time) -> str:
    """Pick the ranking strategy implied by the request's ``time``."""
    return LATEST if time is None else LEAST_CLOUD
