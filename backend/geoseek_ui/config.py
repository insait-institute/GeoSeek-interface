"""One config, env-overridable. Every path and data source the app touches comes from here."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MODALITIES = ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]  # the only five the UI shows
NATIVE_GSD_M = {"sentinel2_rgb": 10.0, "landsat_rgb": 30.0, "sentinel1_sar": 10.0, "modis": 250.0, "viirs": 250.0}
MODALITY_CUTOFF = {
    "landsat_rgb": "2013-03-25",
    "sentinel1_sar": "2015-03-13",
    "sentinel2_rgb": "2015-10-01",
    "modis": "2000-02-24",
    "viirs": "2018-01-05",
}
MODALITY_LABEL = {
    "modis": "MODIS 250 m",
    "viirs": "VIIRS 250 m",
    "sentinel2_rgb": "Sentinel-2 10 m",
    "sentinel1_sar": "Sentinel-1 SAR 10 m",
    "landsat_rgb": "Landsat 30 m",
}

ENV_PREFIX = "GEOSEEK_UI_"


def _expand(p: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(p)))


@dataclass
class Config:
    mode: str = "local"  # local (one person's machine: the benchmark is theirs alone) | server (the shared one)
    splits: list[Path] = field(default_factory=list)
    taxonomy: Path = Path("class_descriptions.json")
    # one line per record: where and when the player starts (the same start the models are given); see data.start_of
    start_points: Path | None = None
    log_dir: Path = Path("./logs")
    votes_dir: Path = Path("./votes")  # one append-only JSONL per reviewer name: every confirmed answer
    cache_dir: Path = Path("./cache")
    max_px: int = 1000
    fetch_timeout_s: int = 120  # a live fetch longer than this is answered "no data (timed out)"; it still counts
    scrubber_pad_days: tuple[int, int] = (90, 30)
    # the brief's "days with scenes" for Sentinel-2 / Sentinel-1 / Landsat: the live catalogue over this radius around
    # the start point and the scrubber window (never the record's own listing, whose span depends on the cause)
    brief_listing_radius_km: float = 10.0
    basemap_tiles: str = ""
    basemap_subdomains: list[str] = field(default_factory=list)
    basemap_attribution: str = ""
    fetcher: dict[str, str] = field(default_factory=dict)
    source_file: Path | None = None



def load_config(path: str | os.PathLike | None = None) -> Config:
    """config.toml (or GEOSEEK_UI_CONFIG), then GEOSEEK_UI_<KEY> env overrides for scalar/list keys."""
    here = Path(__file__).resolve().parents[2]
    p = Path(path or os.environ.get(ENV_PREFIX + "CONFIG") or here / "config.toml")
    raw = tomllib.loads(p.read_text()) if p.exists() else {}
    base = p.parent if p.exists() else here
    for key in (
        "mode",
        "taxonomy",
        "start_points",
        "log_dir",
        "votes_dir",
        "cache_dir",
        "max_px",
        "fetch_timeout_s",
        "basemap_tiles",
        "basemap_attribution",
    ):
        v = os.environ.get(ENV_PREFIX + key.upper())
        if v is not None:
            raw[key] = int(v) if key in ("max_px", "fetch_timeout_s") else v
    if os.environ.get(ENV_PREFIX + "SPLITS"):
        raw["splits"] = os.environ[ENV_PREFIX + "SPLITS"].split(",")

    def rel(x: str) -> Path:
        q = _expand(x)
        return q if q.is_absolute() else (base / q).resolve()

    cfg = Config(
        mode=raw.get("mode", "local"),
        splits=[rel(s) for s in raw.get("splits", [])],
        taxonomy=rel(raw.get("taxonomy", "class_descriptions.json")),
        start_points=rel(raw["start_points"]) if raw.get("start_points") else None,
        log_dir=rel(raw.get("log_dir", "./logs")),
        votes_dir=rel(raw.get("votes_dir", "./votes")),
        cache_dir=rel(raw.get("cache_dir", "./cache")),
        max_px=int(raw.get("max_px", 1000)),
        fetch_timeout_s=int(raw.get("fetch_timeout_s", 120)),
        scrubber_pad_days=tuple(raw.get("scrubber_pad_days", [90, 30]))[:2],  # type: ignore[arg-type]
        brief_listing_radius_km=float(raw.get("brief_listing_radius_km", 10.0)),
        basemap_tiles=raw.get("basemap_tiles", ""),
        basemap_subdomains=list(raw.get("basemap_subdomains", [])),
        basemap_attribution=raw.get("basemap_attribution", ""),
        fetcher=raw.get("fetcher", {}),
        source_file=p if p.exists() else None,
    )
    return cfg
