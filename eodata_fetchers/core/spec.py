"""Modality / source specs — the declarative glue the builder stitches.

A :class:`ModalitySpec` names, in priority order, the :class:`SourcePlan`\\s that
can serve it. Each plan pairs a discovery + reader + cache policy + an ordered
transform chain, plus the quality tier and attribution recorded in provenance.
Adding a source is a new ``SourcePlan``; adding a capability is a new block.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ..discovery.base import Discovery
from ..io.base import Reader
from ..transforms.base import Transform


@dataclass
class SourcePlan:
    id: str
    quality: str                          # "rtc" | "l2a" | "grd_degraded" | ...
    discovery: Discovery
    reader: Reader
    transforms: Sequence[Transform]
    bands: List[str] = field(default_factory=list)
    attribution: str = ""
    max_cloud: Optional[float] = None
    require_coverage: float = 0.0
    variants: Optional[set] = None        # None -> serves all variants
    # Rank candidate scenes by how much of the AOI they cover, best first, instead of by the
    # default recency/cloud order. For SAR there is no cloud cover, so the default ranking falls
    # back to "newest wins" -- which on a wide AOI happily returns a scene clipping one corner
    # while a fully-covering scene from the same window sits behind it. Measured on Antarctic
    # Sentinel-1: 15% of AOIs that returned nothing usable did have a covering scene available.
    # Opt-in per plan so optical sources, where recency and cloud are the right criteria, are
    # untouched.
    rank_by_coverage: bool = False
    degraded_warning: Optional[str] = None  # note added to provenance if used

    @property
    def provider(self) -> str:
        """Whose service this plan uses (its discovery's ``provider``)."""
        return self.discovery.provider

    def serves_variant(self, variant: Optional[str]) -> bool:
        return self.variants is None or variant in self.variants


@dataclass
class ModalitySpec:
    name: str
    sources: List[SourcePlan]
    variants: set = field(default_factory=set)
    default_variant: Optional[str] = None
    # Fallback grid when the caller gives neither size nor gsd. A modality sets
    # ``default_gsd`` when it has a native resolution (S2: 10 m) and
    # ``default_size`` when it doesn't (a rendered basemap looks the same at any
    # scale, so a pixel budget is the meaningful default).
    default_gsd: Optional[float] = None
    default_size: Optional[int] = None
    # If every source rejected its scenes as too cloudy, try again with the
    # thresholds lifted rather than returning nothing. A cloudy image of the
    # right place beats NoDataAvailable, and the warning says which it is.
    relax_cloud_if_all_fail: bool = True
    # Sources whose factory raised while building this spec, ``source_id -> exc``.
    # They are absent from ``sources`` but still reported in ``NoDataAvailable``,
    # so one broken source (missing optional dep, absent credential) degrades the
    # priority chain instead of taking the whole modality down.
    build_errors: dict = field(default_factory=dict)

    def sources_for(self, variant: Optional[str]) -> List[SourcePlan]:
        return [s for s in self.sources if s.serves_variant(variant)]
