"""Score: class correct; pin -> cause-footprint distance in km (0 if inside); day error in days; requests used."""

from __future__ import annotations

import datetime as dt
from typing import Any

from shapely.ops import unary_union

from .geometry import distance_km, footprint_geometry


def score(record: dict, cause_slug: str, answer: dict[str, Any] | None, n_requests: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "class_correct": None,
        "pin_km": None,
        "day_error_days": None,
        "n_requests": n_requests,
        "answered": answer is not None,
    }
    if not answer:
        return out
    if answer.get("cause_class") is not None:
        out["class_correct"] = answer["cause_class"] == cause_slug
    pin = answer.get("pin")
    if pin and pin.get("lat") is not None:
        geom = unary_union([footprint_geometry(p) for p in record["cause"]["track"]])
        out["pin_km"] = round(distance_km(float(pin["lat"]), float(pin["lon"]), geom), 2)
    d0: str | None = answer.get("day_from") or answer.get("day")
    d1: str = answer.get("day_to") or d0 or ""
    if d0:
        a, b = sorted((dt.date.fromisoformat(d0), dt.date.fromisoformat(d1)))
        s, e = dt.date.fromisoformat(record["cause"]["time_start"]), dt.date.fromisoformat(record["cause"]["time_end"])
        # time error = the gap between the answer window and the cause window (0 when they overlap) ...
        out["day_error_days"] = 0 if a <= e and b >= s else ((s - b).days if b < s else (a - e).days)
        # ... and how much wider the answer window is than the cause window (precision; 0 when not wider)
        out["window_days"] = (b - a).days + 1
        out["cause_window_days"] = (e - s).days + 1
        out["window_excess_days"] = max(0, out["window_days"] - out["cause_window_days"])
    return out


# A window may be this many days wider than the cause window and still count as solved (the game's snap tolerance).
WINDOW_SLACK_DAYS = 7


def is_solved(score: dict) -> bool:
    """Solved = all three right after looking at at least one image: cause class right, the answer window overlaps the
    cause window and is at most WINDOW_SLACK_DAYS wider than it, pin inside the cause footprint. A right class alone
    is "partly right"; right with no image is a guess."""
    return bool(
        score.get("class_correct") is True
        and score.get("day_error_days") == 0
        and (score.get("window_excess_days") or 0) <= WINDOW_SLACK_DAYS
        and score.get("pin_km") == 0
        and (score.get("n_requests") or 0) > 0
    )


# Time and place are weighed equally: a day off counts as much as DAY_SCALE/KM_SCALE km off
# (one week off == 10 km off, the game's own snap tolerance and default square).
DAY_SCALE = 7.0
KM_SCALE = 10.0


def attempt_rank(score: dict | None) -> tuple:
    """Smaller is better. Order: right cause first; then an answer that gave both a window and a pin beats one
    that left either out; then how many of {time, place} are exact (both > one > none); then how far off in
    time and place together, weighted equally (see DAY_SCALE / KM_SCALE); then fewest requests.
    Time error = gap between the answer window and the cause window + days the window is wider than the cause's."""
    sc = score or {}
    inf = float("inf")
    day = sc.get("day_error_days")
    pin = sc.get("pin_km")
    n_missing = (day is None) + (pin is None)
    # time error = gap to the cause window + how much wider than it the window was (both in days)
    day_off = inf if day is None else float(day) + float(sc.get("window_excess_days") or 0)
    pin_off = inf if pin is None else float(pin)
    n_off = (0 if day_off == 0 else 1) + (0 if pin_off == 0 else 1)
    closeness = day_off / DAY_SCALE + pin_off / KM_SCALE
    return (
        0 if sc.get("class_correct") is True else 1,
        n_missing,
        n_off,
        closeness,
        sc.get("n_requests") or 0,
    )