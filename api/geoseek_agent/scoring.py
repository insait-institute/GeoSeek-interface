"""The GeoSeek scorer: answer files (human or model) -> per-case scores and the benchmark's macro scores.

    PYTHONPATH=api python -m geoseek_agent.scoring --solver my-model=api/runs/votes/my-model.jsonl --out scores/

An answer file is a votes file written by the backend: one JSON line per case, with the cause type, one point and a
day or a window of days. A case with several lines is scored on its first.

Per case:
  cause score  +1 for the right cause type, 0 for cannot_tell or no answer, -1 for a wrong type. Effects with a
               single cause type are left out.
  vIoP         the share of the answered days on which the day lies in the cause's window and the point lies on the
               cause's footprint of that day. 0 when the cause type is wrong.
  progress     goal progress: per answered day, the smaller of 1 - (distance from the point to the footprint) /
               (distance from the start point to the footprint of the start day) and 1 - (days from the day to the
               window) / (days from the start day to the window), each clipped to [0, 1]; the mean over the answered
               days. A term whose start already lies on the cause is 1 if the answer does, else 0. 0 when the cause
               type is wrong.
A footprint that has no record on a day is taken from the record nearest in time.

All scores are averaged over the cases of each cause type, then over the cause types of an effect, then over effects.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import glob
import gzip
import json
import statistics as st
from pathlib import Path
from typing import Any

from pyproj import Transformer
from shapely.geometry import Point, box, shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "test.jsonl.gz"
STARTS = ROOT / "data" / "ui_start_points.jsonl"
METRICS = ["cause_score", "vIoP", "progress"]
COST = ["pictures", "Mpx"]
D = dt.date.fromisoformat


class Period:
    """One period of the cause: its days and its footprint, in a local km frame centred on the footprint."""

    def __init__(self, p: dict[str, Any]):
        self.f, self.t = D(p["from"]), D(p["to"])
        if "geometry" in p and "bbox" not in p:
            g = shape(p["geometry"])
        else:
            b = p["bbox"]
            g = box(b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])
        c = g.centroid
        self.to_km = Transformer.from_crs(
            "EPSG:4326", f"+proj=aeqd +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=km", always_xy=True
        )
        self.g = transform(self.to_km.transform, g)

    def distance_km(self, lat: float, lon: float) -> float:
        return self.g.distance(Point(*self.to_km.transform(lon, lat)))  # 0 inside


class Case:
    def __init__(self, r: dict[str, Any]):
        self.event_id = r["event_id"]
        self.cls = (r["effect_class"], r["cause_class"])
        self.periods = [Period(p) for p in r["cause"]["track"]]
        self.w0, self.w1 = D(r["cause"]["time_start"]), D(r["cause"]["time_end"])
        self.start: tuple[float, float, dt.date] | None = None  # (lat, lon, day), set by load_cases

    def days_off(self, d: dt.date) -> int:
        """Days from d to the cause window (0 inside)."""
        return max((self.w0 - d).days, (d - self.w1).days, 0)

    def holding(self, d: dt.date) -> Period:
        """The period holding day d, else the nearest in time."""
        for p in self.periods:
            if p.f <= d <= p.t:
                return p
        return min(self.periods, key=lambda p: min(abs((d - p.f).days), abs((d - p.t).days)))

    def viop(self, lat: float, lon: float, a: dt.date, b: dt.date) -> float:
        n = (b - a).days + 1
        hit, on = 0, {}
        for i in range(n):
            d = a + dt.timedelta(days=i)
            if not self.w0 <= d <= self.w1:
                continue
            p = self.holding(d)
            if id(p) not in on:
                on[id(p)] = p.distance_km(lat, lon) <= 1e-9
            hit += on[id(p)]
        return hit / n

    def progress(self, lat: float, lon: float, a: dt.date, b: dt.date) -> float | None:
        if self.start is None:
            return None
        s_lat, s_lon, s_day = self.start
        km0, t0 = self.holding(s_day).distance_km(s_lat, s_lon), self.days_off(s_day)
        km_of: dict[int, float] = {}
        total = 0.0
        for i in range((b - a).days + 1):
            d = a + dt.timedelta(days=i)
            p = self.holding(d)
            if id(p) not in km_of:
                km_of[id(p)] = p.distance_km(lat, lon)
            km, t = km_of[id(p)], self.days_off(d)
            space = float(km == 0) if km0 == 0 else max(0.0, 1 - km / km0)
            time = float(t == 0) if t0 == 0 else max(0.0, 1 - t / t0)
            total += min(space, time)
        return total / ((b - a).days + 1)


def load_cases(path: Path = DATA, starts: Path | None = STARTS) -> dict[str, Case]:
    fh = gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")
    cases = {c.event_id: c for c in (Case(json.loads(line)) for line in fh if line.strip())}
    if starts and Path(starts).exists():
        for line in open(starts, encoding="utf-8"):
            if line.strip():
                s = json.loads(line)
                if s["event_id"] in cases:
                    cases[s["event_id"]].start = (s["start_lat"], s["start_lon"], D(s["start_day"]))
    return cases


def single_cause_effects(cases: dict[str, Case]) -> set[str]:
    causes = collections.defaultdict(set)
    for c in cases.values():
        causes[c.cls[0]].add(c.cls[1])
    return {e for e, cs in causes.items() if len(cs) == 1}


def read_answers(paths: list[str], cases: dict[str, Case]) -> dict[str, dict[str, Any]]:
    """{event_id: answer} for one solver: the first line of each case."""
    rows = []
    for pat in paths:
        for f in sorted(glob.glob(pat)) or [pat]:
            rows += [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
    out: dict[str, dict[str, Any]] = {}
    for v in sorted(rows, key=lambda v: v.get("t", "")):
        if v.get("event_id") in cases and v["event_id"] not in out:
            out[v["event_id"]] = normalise(v)
    return out


def normalise(v: dict[str, Any]) -> dict[str, Any]:
    """A votes line as one answer."""
    a = v.get("answer") or {}
    pin = a.get("pin") or {}
    d0 = a.get("day_from") or a.get("day")
    sc = v.get("score") or {}
    cause, px = a.get("cause_class"), sc.get("pixels")
    return {
        "cause": cause if cause is not None else "cannot_tell",
        "no_answer": cause is None,
        "lat": pin.get("lat"),
        "lon": pin.get("lon"),
        "d0": d0,
        "d1": a.get("day_to") or d0,
        "pictures": sc.get("n_requests"),
        "Mpx": px / 1e6 if px is not None else None,
    }


def score_case(c: Case, ans: dict[str, Any], single: set[str]) -> dict[str, Any]:
    given = c.cls[0] in single  # a single cause type: nothing to choose
    ok = given or ans["cause"] == c.cls[1]
    out: dict[str, Any] = {
        "cause_score": None if given else (1.0 if ok else 0.0 if ans["cause"] == "cannot_tell" else -1.0)
    }
    usable = ok and ans["lat"] is not None and ans["d0"]
    a, b = sorted((D(ans["d0"][:10]), D(ans["d1"][:10]))) if usable else (None, None)
    out["vIoP"] = c.viop(ans["lat"], ans["lon"], a, b) if usable else 0.0
    out["progress"] = (c.progress(ans["lat"], ans["lon"], a, b) if usable else 0.0) if c.start else None
    out["pictures"], out["Mpx"], out["no_answer"] = ans["pictures"], ans["Mpx"], ans["no_answer"]
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: {cls, ...scores} -> per cause type, per effect (the mean of its cause types) and overall (the mean of the
    effects)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    per = {k: {"n": len(v), **{m: mean(r[m] for r in v) for m in METRICS + COST}} for k, v in sorted(by.items())}
    eff = collections.defaultdict(list)
    for k, p in per.items():
        eff[k[0]].append(p)
    per_effect = {
        e: {"n": sum(p["n"] for p in ps), **{m: mean(p[m] for p in ps) for m in METRICS + COST}}
        for e, ps in sorted(eff.items())
    }
    return {
        "n": len(rows),
        "scores": {m: mean(p[m] for p in per_effect.values()) for m in METRICS + COST},
        "zero_vIoP_cause_types": sum(p["vIoP"] == 0 for p in per.values()),
        "no_answer": sum(bool(r["no_answer"]) for r in rows),
        "per_effect": per_effect,
        "per_cause_type": {f"{k[0]}/{k[1]}": v for k, v in per.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", action="append", required=True, help="NAME=FILE_OR_GLOB[,FILE_OR_GLOB...] (repeat)")
    ap.add_argument("--data", default=str(DATA), help="the test records")
    ap.add_argument("--starts", default=str(STARTS), help="the start point and day of each case")
    ap.add_argument("--out", required=True, help="output folder: cases.csv and summary.json")
    a = ap.parse_args()

    cases = load_cases(Path(a.data), Path(a.starts))
    single = single_cause_effects(cases)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["solver", "event_id", "effect_class", "cause_class", *METRICS, *COST, "no_answer"])
        for spec in a.solver:
            name, _, files = spec.partition("=")
            rows = {
                e: {"cls": cases[e].cls, **score_case(cases[e], x, single)}
                for e, x in read_answers(files.split(","), cases).items()
            }
            for e, r in sorted(rows.items()):
                w.writerow([name, e, *r["cls"], *(r[m] for m in METRICS + COST), int(r["no_answer"])])
            summary[name] = aggregate(list(rows.values()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"{'solver':<32}{'cases':>6}{'cause':>8}{'vIoP':>8}{'progress':>10}")
    for name, g in summary.items():
        s = g["scores"]
        cells = [("-" if s[m] is None else f"{100 * s[m]:.1f}") for m in METRICS]
        print(f"{name:<32}{g['n']:>6}{cells[0]:>8}{cells[1]:>8}{cells[2]:>10}")


if __name__ == "__main__":
    main()
