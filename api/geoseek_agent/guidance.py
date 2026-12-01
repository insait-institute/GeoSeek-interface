"""What the model is told: the same facts a human solver gets in the UI, adapted only where the UI names a mouse or a
key. The sensor facts and the search guide are read from the frontend's own source at import time, so the two can
never drift apart: frontend/src/sensors.ts (SENSORS, shown on the welcome page and the sensor bar) and
frontend/src/components/GuideButton.tsx (GUIDE, the search guide shown on the (i) button).

No absolute time reaches the model. Sensors go by generic names (the UI's short labels: "low-res daily A", "radar",
...), not by mission (MODIS, Sentinel-2, ...), and no sensor's first year or first day is given: with the public
launch dates either would give day 0's calendar date. So the facts read from the frontend lose their mission names and
"since <year>", and the brief, list_days and fetch_image never say on which day a sensor starts.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"
SOURCES = ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]  # the backend's names
# the names the model uses: the UI's short labels (sensors.ts `short`), never the mission
PUBLIC = {
    "modis": "lowres_daily_a",
    "viirs": "lowres_daily_b",
    "sentinel2_rgb": "highres_photo",
    "sentinel1_sar": "radar",
    "landsat_rgb": "medres_photo",
}
MODALITIES = [PUBLIC[m] for m in SOURCES]
SOURCE = {v: k for k, v in PUBLIC.items()}
DAILY = ("modis", "viirs")  # daily composites: every day from the sensor's first day
# mission names and launch years in the frontend's text, as the model reads them instead
_MISSIONS = [
    (r"MODIS\s*/\s*VIIRS", "the daily low-res photos"),
    (r"\bMODIS\b", "low-res daily A"),
    (r"\bVIIRS\b", "low-res daily B"),
    (r"\bSentinel[- ]?2\b", "high-res photo"),
    (r"\bSentinel[- ]?1\b", "radar"),
    (r"\bLandsat( ?\d)?\b", "medium-res photo"),
    (r"\bSentinel\b", "satellite"),
    (r"from a newer satellite", "from a second satellite"),
    (r",?\s*since (?:early |mid |late )?(?:19|20)\d\d\b", ""),
]


def generic(text: str) -> str:
    """The text without mission names or launch years (see the module doc)."""
    for pat, new in _MISSIONS:
        text = re.sub(pat, new, text, flags=re.IGNORECASE)
    return text


def _sensors() -> dict[str, dict[str, str]]:
    src = (FRONTEND / "sensors.ts").read_text(encoding="utf-8")
    out: dict[str, dict[str, str]] = {}
    for m in SOURCES:
        block = re.search(rf"\n  {m}: \{{(.*?)\n  \}},", src, re.S)
        if not block:
            raise RuntimeError(f"sensor {m} not found in {FRONTEND / 'sensors.ts'}")
        out[PUBLIC[m]] = {
            k: generic(v.replace('\\"', '"'))
            for k, v in re.findall(r'(\w+): "((?:[^"\\]|\\.)*)"', block.group(1))
            if k != "tech"  # the mission name
        }
    return out


def _guide() -> str:
    src = (FRONTEND / "components" / "GuideButton.tsx").read_text(encoding="utf-8")
    m = re.search(r"const GUIDE = `(.*?)`;", src, re.S)
    if not m:
        raise RuntimeError("GUIDE not found in GuideButton.tsx")
    return generic(m.group(1).strip())


SENSORS = _sensors()
GUIDE = _guide()


def sensor_lines() -> str:
    """One paragraph per sensor, the welcome page's facts verbatim, keyed by the tool's modality name."""
    out = []
    for m in MODALITIES:
        s = SENSORS[m]
        out.append(
            f"- {m} ({s['name']}): {s['what']}. Sharpness: {s['sharpness']}. How often: {s['revisit']}. "
            f"Where: {s['where']}. Ruined by: {s['blockedBy']}. Good for: {s['goodFor']}."
        )
    return "\n".join(out)


def system_prompt(budget: int, include_guide: bool = True) -> str:
    """The standing instructions: give this as the system prompt (or the first instructions) of every case."""
    text = f"""You play one case of GeoSeek, as a human solver does in the GeoSeek UI. You are told what was seen from \
space (the effect), where (the START POINT) and when (DAY 0). Find its cause: which cause class, where (one point on \
the cause itself, not on the effect) and when (one day, or a window of days).

HOW IT WORKS
1. Look. Positions are kilometres east and north of the start point (negative = west / south); days are counted from \
day 0 (negative = before). No date or coordinate is shown, and there is no base map: names and places were removed \
on purpose. That one point and one day are all you get.
2. Request pictures. Choose an area (its centre in km east/north and its width and height in km, any rectangle), a \
day and a sensor: one picture of that area on that day. A picture has at most 1000 pixels on a side, so a large area \
means coarse pixels: zoom in (request a smaller area) to see detail. A request that brings nothing back costs \
nothing. The fewer pictures you need, the better; you can receive at most {budget}.
3. Move in space and time. Look at the days before and after; request a new area to look nearby or upstream. Think \
about the physics: smoke drifts from a fire, flood water comes from upstream, an oil streak trails a ship.
4. Answer. Choose the cause from the options, give one point on it (required, unless you answer cannot_tell) and \
say when it happened: one day, or a window of days when your pictures bracket it. The answer is final.

TOOLS
- list_days: which days have a picture over an area, per sensor (free).
- fetch_image: one picture, of one sensor, one area, one day (counts against your {budget} pictures if one comes back).
- view_map: the map as a human sees it: all your pictures of one day drawn together where they belong, over any \
area (free; it shows only pictures you already have).
- answer: your final answer.

SENSORS
{sensor_lines()}
"""
    if include_guide:
        text += f"\nSEARCH GUIDE\n\n{GUIDE}\n"
    return text


def brief_text(brief: dict[str, Any], frame: Any, budget: int, cutoffs: dict[str, str]) -> str:
    """The case itself, from the backend's redacted brief: give it as the first message of the case. `cutoffs` are
    each sensor's first day (the backend's names); the day a sensor starts is never named."""
    e = brief["effect"]
    opts = "\n".join(
        f"- {o['slug']}: {o.get('definition') or ('you cannot tell the cause' if o['slug'] == 'cannot_tell' else '')}"
        for o in brief["cause_options"]
    )
    t0, t1 = frame.offset(brief["scrubber"]["from"]), frame.offset(brief["scrubber"]["to"])
    listed = e.get("days") or {}
    days = []
    for m in SOURCES:
        cut = frame.offset(cutoffs[m])
        if m in DAILY:  # daily composites: every day from the sensor's first day, as the UI shows them
            days.append(f"  {PUBLIC[m]}: " + ("every day" if cut <= t0 else "none" if cut > t1 else "on some days"))
        else:  # the case's own list, made for the area around the start point
            days.append(days_text({m: listed.get(m, {})}, frame))
    lines = [
        f"EFFECT ({brief['effect_class']}): {e['description_no_context']}",
        "It was seen at the START POINT (0 km east, 0 km north) on DAY 0.",
        "",
        "CAUSE OPTIONS:",
        opts,
        "",
        f"Days with pictures near the start point, per sensor, from day {t0} to day {t1} (other days and areas: "
        "list_days):",
        *days,
        "",
        f"You can receive at most {budget} pictures.",
    ]
    return "\n".join(lines)


def days_text(days: dict[str, dict[str, dict]], frame: Any) -> str:
    """Days with a scene, per sensor; `days` is keyed by the backend's names, the text uses the public ones."""
    out = []
    for m in SOURCES:
        if m not in days:
            continue
        ok = sorted(
            (frame.offset(d), v.get("cloud"))
            for d, v in days[m].items()
            if (v.get("n_scenes") or 0) > 0 or v.get("fetchable")
        )
        if m in DAILY and ok and len(ok) == (ok[-1][0] - ok[0][0] + 1):
            out.append(f"  {PUBLIC[m]}: every day from day {ok[0][0]} to day {ok[-1][0]}")
            continue
        out.append(
            f"  {PUBLIC[m]}: " + (", ".join(f"{o}" + (f" (cloud {c:.0f}%)" if c is not None else "") for o, c in ok) or "none")
        )
    return "\n".join(out)
