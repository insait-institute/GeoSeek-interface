"""Loads the JSONL splits and the taxonomy once."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO, Any

from .config import MODALITIES, Config

HIDDEN_TOP = ("title", "source_url", "cause_class", "cause", "human_verification", "data_type", "split", "_split")
HIDDEN_SIDE = (
    "description",
    "context_reason",
    "anchor_place",
    "anchor_context",
    "geocode_status",
    "geocode_matched_name",
)


def code_of(event_id: str) -> str:
    """The opaque case code shown to players: event ids name their source, and the source names the cause."""
    return "c" + hashlib.sha1(event_id.encode()).hexdigest()[:7]


@dataclass
class Dataset:
    records: dict[str, dict[str, Any]]
    order: list[str]
    taxonomy: dict[str, Any]
    codes: dict[str, str]  # code -> event_id

    def get(self, key: str) -> dict[str, Any]:
        """By event id or by case code."""
        return self.records[self.codes.get(key, key)]

    def resolve(self, key: str) -> str:
        eid = self.codes.get(key, key)
        if eid not in self.records:
            raise KeyError(key)
        return eid


def open_text(path: Path) -> IO[str]:
    """A split file, plain or gzipped (.gz)."""
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def start_of(r: dict[str, Any]) -> dict[str, Any]:
    """Where and when the player starts: the record's line in the start-points file (`start_points` in the config,
    eval/ui_start_points.jsonl: the same point and day the models are given). Only without that file, the effect's
    first observation."""
    if r.get("_start"):
        return r["_start"]
    p = r["effect"]["track"][0]
    return {"lat": p["lat"], "lon": p["lon"], "day": r["effect"]["time_start"], "kind": "effect_first_observation"}


def load_dataset(cfg: Config) -> Dataset:
    records: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for path in cfg.splits:
        split = path.name.split(".")[0]
        with open_text(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                r["_split"] = split
                r["_source"] = source_key(r)
                if r["event_id"] in records:  # the same event in two split files: keep the first, never list it twice
                    continue
                records[r["event_id"]] = r
                order.append(r["event_id"])
    if cfg.start_points:  # every record loaded must have its start: a case is never played from a guessed one
        starts: dict[str, dict[str, Any]] = {}
        with open(cfg.start_points) as fh:
            for line in fh:
                if line.strip():
                    s = json.loads(line)
                    starts[s["event_id"]] = s
        missing = [eid for eid in order if eid not in starts]
        if missing:
            raise ValueError(f"{len(missing)} records have no start point in {cfg.start_points}, e.g. {missing[:3]}")
        for eid in order:
            s = starts[eid]
            records[eid]["_start"] = {
                "lat": float(s["start_lat"]),
                "lon": float(s["start_lon"]),
                "day": date.fromisoformat(s["start_day"]).isoformat(),
                "kind": s.get("start_kind"),
            }
    taxonomy = json.loads(cfg.taxonomy.read_text()) if cfg.taxonomy.exists() else {"effect_classes": {}}
    codes = {code_of(eid): eid for eid in order}
    assert len(codes) == len(order), "case code collision"
    return Dataset(records, order, taxonomy, codes)


FIXED_TOP = {
    "event_id",
    "title",
    "source_url",
    "effect_class",
    "cause_class",
    "cause",
    "effect",
    "human_verification",
    "data_type",
    "_split",
    "_source",
}


def source_key(r: dict[str, Any]) -> str | None:
    """The one dict named after the source (description.md §2)."""
    for k, v in r.items():
        if k not in FIXED_TOP and isinstance(v, dict):
            return k
    return None


def dataset_pairs(ds: Dataset, cfg: Config) -> dict[str, list[str]]:
    """effect class -> the cause classes that occur with it in the loaded records, in taxonomy order. These are the
    benchmark's class pairs; nothing else is ever offered."""
    pairs: dict[str, set[str]] = {}
    for r in ds.records.values():
        pairs.setdefault(r["effect_class"], set()).add(r["cause_class"])
    out: dict[str, list[str]] = {}
    for eff, causes in pairs.items():
        order = list(ds.taxonomy.get("effect_classes", {}).get(eff, {}).get("cause_classes", {}))

        def key(c: str, order: list[str] = order) -> tuple[int, str]:
            return (order.index(c) if c in order else len(order), c)

        out[eff] = sorted(causes, key=key)
    return out


def cause_options(ds: Dataset, cfg: Config, r: dict[str, Any]) -> list[dict[str, str]]:
    """The multiple-choice options for a case: only the cause classes that exist for its effect class in the
    dataset (the benchmark's class pairs), each with its one-line definition from the taxonomy."""
    eff = r["effect_class"]
    defs = ds.taxonomy.get("effect_classes", {}).get(eff, {}).get("cause_classes", {})
    causes = dataset_pairs(ds, cfg).get(eff, [r["cause_class"]])
    # slug = the dataset's class name (what is stored and compared); label and definition from the taxonomy entry
    return [
        {
            "slug": c,
            "label": c.replace("_", " "),
            "definition": defs.get(c, {}).get("definition", ""),
        }
        for c in causes
    ]


def period_imagery(period: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The period's imagery listing restricted to the five modalities."""
    return {m: v for m, v in (period.get("imagery") or {}).items() if m in MODALITIES}
