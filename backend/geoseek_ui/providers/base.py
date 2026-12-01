"""The image provider interface and its data types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from ..config import Config
from ..data import period_imagery
from ..geometry import grid_corners

Image.MAX_IMAGE_PIXELS = None


@dataclass
class DayInfo:
    day: str
    coverage: float
    cloud: float | None  # lowest cloud over the box among the day's scenes; None when not measured
    n_scenes: int
    in_window: bool  # inside the period's from..to (False for padding days)
    fetchable: bool  # the catalogue lists a scene on this day


@dataclass
class ImageRequest:
    modality: str
    lat: float
    lon: float
    radius_m: float
    time: str  # YYYY-MM-DD

    def args(self) -> dict[str, Any]:
        """Exactly the model's tool-call schema."""
        return {
            "modality": self.modality,
            "lat": self.lat,
            "lon": self.lon,
            "radius_m": self.radius_m,
            "time": self.time,
        }


@dataclass
class FetchResult:
    path: Path  # image file on disk
    grid: dict[str, Any]  # crs, transform, width, height of the SERVED pixels (after any crop)
    modality: str
    day: str  # the day actually served
    window: tuple[int, int, int, int] | None = None  # crop window in the file's pixels, None = whole file
    source: str = ""
    scene_ids: list[str] = field(default_factory=list)
    cloud: float | None = None
    coverage: float | None = None
    gsd_m: float = 0.0
    cached: bool = True
    note: str = ""  # how the result was obtained (downloaded or from the cache)

    def corners(self) -> list[list[float]]:
        return grid_corners(self.grid)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("path"), d.pop("window")
        d["corners"] = self.corners()
        return d


@dataclass
class NoData:
    reason: str


class ImageProvider(Protocol):
    name: str

    def list_days(self, record: dict, side: str, period_idx: int, modality: str) -> list[DayInfo]: ...
    def fetch(self, req: ImageRequest) -> FetchResult | NoData: ...
    def availability(self, modality: str, lat: float, lon: float, radius_m: float, t0: str, t1: str) -> dict[str, dict]:
        """{day: {n_scenes, cloud}} the catalogue knows over the AOI and window: a lookup, never a request."""
        ...


def listing_cloud(entry: dict[str, Any] | None) -> float | None:
    if not entry:
        return None
    clouds = [s.get("cloud_cover") for s in entry.get("scenes", []) if s.get("cloud_cover") is not None]
    return min(clouds) if clouds else None


def days_from_record(record: dict, side: str, period_idx: int, modality: str) -> list[DayInfo]:
    """The days the record lists for one period and sensor."""
    period = record[side]["track"][period_idx]
    out = []
    for day, v in sorted(period_imagery(period).get(modality, {}).items()):
        n_scenes = len(v.get("scenes", []))
        out.append(
            DayInfo(
                day=day,
                coverage=float(v.get("coverage") or 0.0),
                cloud=listing_cloud(v),
                n_scenes=n_scenes,
                in_window=period["from"] <= day <= period["to"],
                fetchable=n_scenes > 0,
            )
        )
    return out


def make_provider(cfg: Config, dataset) -> ImageProvider:
    from .fetcher import FetcherProvider

    return FetcherProvider(cfg, dataset)
