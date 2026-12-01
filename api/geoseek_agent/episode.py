"""One case played by a model through the GeoSeek backend, under the rules of the human UI.

Everything that reaches the data goes through the backend's own endpoints (the ones the browser calls), so a model's
pictures, catalogue answers, logs, votes and scores come from the same code as a human's. The rules the browser
applies before it asks the backend (frontend/src/store.ts, request()) are applied here the same way:

- a sensor already fetched for the same area and day is not asked again;
- a sensor with no scene over the area that day (per the live catalogue), or not yet in orbit, is not asked;
- a sensor, area and day that already came back empty (not for a passing reason) is not asked again;
- an area wider than 4000 km is refused.

Skipped requests are logged as the browser logs them (`request_skipped`) and cost nothing. One rule is the model's
own: the picture budget (the UI has none; a model has as many pictures as its context holds).

The model names sensors by their generic names (guidance.MODALITIES: "lowres_daily_a", "radar", ...); they are mapped
to the backend's names here. No text says a sensor did not exist yet or on which day it starts: a day before a sensor's
first day reads like any day without a scene (see guidance's module doc).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import guidance, mapview
from .frame import Frame, pixel_to_lonlat

BOX_SENSORS = ("sentinel2_rgb", "sentinel1_sar", "landsat_rgb")  # strip sensors: availability depends on the box
TRANSIENT = re.compile(r"timed out|timeout|TransientNetwork|RateLimited|circuit open|worker", re.I)  # store.ts
MAX_RADIUS_M = 2_000_000
AVAIL_BLOCK_DAYS = 120  # catalogue lookups are asked in fixed 120-day blocks, so repeated checks hit the cache


# ------------------------------------------------------------------------------------------------- transport
class BackendRefused(ValueError):
    """The backend refused a request as invalid (400/422), e.g. an area outside 0.002-4000 km: the model's bad
    argument, told back to it as a tool result (a ValueError, so call() reports it), not a failure of the case."""


def _refused(status: int, detail: str) -> None:
    if status in (400, 422):
        try:
            detail = json.loads(detail).get("detail", detail)
        except (ValueError, AttributeError):
            pass
        raise BackendRefused(str(detail)[:300])


class HttpBackend:
    """The backend over HTTP (a running `make backend`, e.g. http://127.0.0.1:8100)."""

    def __init__(self, base_url: str, timeout_s: float = 300):
        self.base, self.timeout = base_url.rstrip("/"), timeout_s

    def call(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> Any:
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, method=method, data=data, headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            _refused(e.code, e.read().decode(errors="replace"))
            raise

    def raw(self, path: str) -> bytes:
        with urllib.request.urlopen(self.base + path, timeout=self.timeout) as r:
            return r.read()


class InProcessBackend:
    """The backend app in this process (a FastAPI TestClient): tests, or a single-process harness."""

    def __init__(self, client: Any):
        self.c = client

    def call(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> Any:
        r = self.c.request(method, path, json=body, params=params)
        _refused(r.status_code, r.text)
        r.raise_for_status()
        return r.json()

    def raw(self, path: str) -> bytes:
        r = self.c.get(path)
        r.raise_for_status()
        return r.content


# ------------------------------------------------------------------------------------------------- results
@dataclass
class ToolResult:
    """What goes back to the model: text, and PNG images when there are any."""

    text: str
    images: list[bytes] = field(default_factory=list)
    done: bool = False  # the case is over (answer given)


@dataclass
class Picture:
    id: str  # "p1", "p2", ... in the order received
    modality: str  # the backend's name (guidance.SOURCES)
    day: int  # offset of the day served
    png: bytes
    grid: dict[str, Any]
    corners: list[list[float]]  # [lon, lat] TL, TR, BR, BL
    box: tuple  # (lat, lon, radius_m, half_e_m, half_n_m) as requested
    gsd_m: float | None = None


class Episode:
    """One case. `start()` opens it; then `list_days`, `fetch_image`, `view_map`, and finally `answer`.
    `call(name, args)` runs a tool by name with the arguments of the tool schemas (tools.py)."""

    def __init__(self, backend: Any, case: str, name: str, budget: int, view_max_px: int = 1000):
        self.b, self.case, self.name, self.budget, self.view_max_px = backend, case, name, budget, view_max_px
        self.pictures: list[Picture] = []
        self.views: dict[str, mapview.View] = {}
        self.requests: list[dict[str, Any]] = []  # every request sent: args + result (status, reason)
        self.score: dict[str, Any] | None = None
        self._last_square: tuple | None = None
        self._last_time: str | None = None

    # ---------------------------------------------------------------------------------------------- open
    def start(self) -> None:
        self.sid = self.b.call("POST", "/api/session")["session_id"]
        self.b.call("POST", f"/api/session/{self.sid}/name", {"name": self.name})
        self.brief = self.b.call("GET", f"/api/pair/{self.case}", params={"session_id": self.sid})
        self.code = self.brief["code"]
        self.config = self.b.call("GET", "/api/config")
        e = self.brief["effect"]
        self.frame = Frame(e["anchor"]["lat"], e["anchor"]["lon"], e["day"])
        self.options = [o["slug"] for o in self.brief["cause_options"]]

    def system_prompt(self, include_guide: bool = True) -> str:
        return guidance.system_prompt(self.budget, include_guide)

    def brief_text(self) -> str:
        return guidance.brief_text(self.brief, self.frame, self.budget, self.config["cutoffs"])

    @property
    def n_pictures(self) -> int:
        return len(self.pictures)

    # ---------------------------------------------------------------------------------------------- helpers
    def _log(self, action: str, args: dict[str, Any]) -> None:
        try:
            self.b.call("POST", f"/api/session/{self.sid}/log", {"event_id": self.code, "action": action, "args": args})
        except Exception:  # a log line must never break a case (the browser ignores these failures too)
            pass

    def _box(self, east_km: float, north_km: float, width_km: float, height_km: float) -> tuple:
        if not (width_km > 0 and height_km > 0):
            raise ValueError("width_km and height_km must be positive")
        lat, lon = self.frame.to_latlon(east_km, north_km)
        he, hn = width_km * 500.0, height_km * 500.0
        r = max(he, hn)
        return (lat, lon, r, he if he < r or hn < r else None, hn if he < r or hn < r else None)

    def _availability(self, box: tuple, mods: list[str], t0: str, t1: str) -> dict[str, dict]:
        lat, lon, r = box[:3]
        try:
            return self.b.call(
                "GET",
                f"/api/pair/{self.code}/availability",
                params={
                    "session_id": self.sid,
                    "lat": lat,
                    "lon": lon,
                    "radius_m": r,
                    "start": t0,
                    "end": t1,
                    "modalities": ",".join(mods),
                },
            )
        except Exception:
            return {}  # a failed search leaves the days unknown: requests go ahead, as in the UI

    def _day_status(self, m: str, date: str, box: tuple) -> str:
        """store.ts dayStatus: fetched | not yet in orbit | no scene | scene | unknown."""
        if any(p.modality == m and self.frame.date(p.day) == date and p.box == box for p in self.pictures):
            return "fetched"
        if date < self.config["cutoffs"][m]:
            return "not yet in orbit"
        if m not in BOX_SENSORS:
            info = (self.brief["effect"].get("days") or {}).get(m, {}).get(date)
            if info:
                return "no scene" if info.get("n_scenes") == 0 and not info.get("fetchable") else "scene"
        d = dt.date.fromisoformat(date)
        k = (d - dt.date(2000, 1, 1)).days // AVAIL_BLOCK_DAYS
        b0 = dt.date(2000, 1, 1) + dt.timedelta(days=k * AVAIL_BLOCK_DAYS)
        av = self._availability(box, [m], b0.isoformat(), (b0 + dt.timedelta(days=AVAIL_BLOCK_DAYS - 1)).isoformat())
        if m not in av:
            return "unknown"
        live = av[m].get(date)
        return "no scene" if not live or not live.get("n_scenes") else "scene"

    def _unknown(self, names: list[str]) -> str | None:
        bad = [m for m in names if m not in guidance.SOURCE]
        if bad:
            return f"unknown sensor(s): {', '.join(map(str, bad))}; the sensors are {', '.join(guidance.MODALITIES)}"
        return None

    def _caption(self, p: Picture) -> str:
        (w, n), (e, s) = (
            self.frame.to_km(p.corners[0][1], p.corners[0][0]),
            self.frame.to_km(p.corners[2][1], p.corners[2][0]),
        )
        return (
            f"picture {p.id}: {guidance.PUBLIC[p.modality]}, day {p.day}, {p.grid['width']} x {p.grid['height']} px"
            + (f", {p.gsd_m:.0f} m per pixel" if p.gsd_m else "")
            + f"; top-left corner {w:.1f} km east, {n:.1f} km north"
            + f"; bottom-right corner {e:.1f} km east, {s:.1f} km north"
            + f"; {self.n_pictures} of {self.budget} pictures used"
        )

    # ---------------------------------------------------------------------------------------------- tools
    def list_days(
        self,
        modalities: list[str],
        east_km: float,
        north_km: float,
        width_km: float,
        height_km: float,
        from_day: int,
        to_day: int,
    ) -> ToolResult:
        bad = self._unknown(modalities)
        if bad:
            return ToolResult(bad)
        lo, hi = sorted((int(from_day), int(to_day)))
        box = self._box(east_km, north_km, width_km, height_km)
        src = [guidance.SOURCE[m] for m in modalities]
        av = self._availability(box, src, self.frame.date(lo), self.frame.date(hi))
        lines = [f"days with a picture over that area, day {lo} to day {hi}:"]
        for m, s in zip(modalities, src):
            if s not in av:
                lines.append(f"  {m}: the catalogue did not answer (unknown: a request may still work)")
                continue
            lines.append(guidance.days_text({s: av[s]}, self.frame) if av[s] else f"  {m}: none")
        return ToolResult("\n".join(lines))

    def fetch_image(
        self,
        modality: str,
        east_km: float,
        north_km: float,
        width_km: float,
        height_km: float,
        day: int,
        return_image: bool = True,
    ) -> ToolResult:
        bad = self._unknown([modality])
        if bad:
            return ToolResult(bad)
        src = guidance.SOURCE[modality]  # the backend's name
        box = self._box(east_km, north_km, width_km, height_km)
        date = self.frame.date(int(day))
        if box[2] > MAX_RADIUS_M:
            return ToolResult(
                f"area too large ({max(width_km, height_km):.0f} km across): the biggest request is "
                "4000 km across (nothing was requested)"
            )
        if box != self._last_square:
            lat, lon, r, he, hn = box
            self._log(
                "set_square",
                {"lat": lat, "lon": lon, "radius_m": r, **({"half_e_m": he, "half_n_m": hn} if he is not None else {})},
            )
            self._last_square = box
        if date != self._last_time:
            self._log("set_time", {"time": date})
            self._last_time = date
        status = self._day_status(src, date, box)
        aoi = {"lat": box[0], "lon": box[1], "radius_m": box[2]}
        if status in ("no scene", "not yet in orbit"):
            self._log("request_skipped", {"modalities": [src], "time": date, "reason": "no scene", "aoi": aoi})
            return ToolResult(
                f"{modality}: no scene over this area on day {day} (no picture is available); nothing was requested, "
                "nothing used. Pick another day, sensor or area."
            )
        have = next(
            (p for p in self.pictures if p.modality == src and self.frame.date(p.day) == date and p.box == box),
            None,
        )
        if have:
            self._log(
                "request_skipped", {"modalities": [src], "time": date, "reason": "already fetched", "aoi": aoi}
            )
            return ToolResult(f"{modality}, day {day}, this area: already received as picture {have.id} (nothing used)")
        if any(
            q["modality"] == src
            and q["time"] == date
            and q["box"] == box
            and q["status"] != "ok"
            and not TRANSIENT.search(q.get("reason") or "")
            for q in self.requests
        ):
            self._log(
                "request_skipped",
                {"modalities": [src], "time": date, "reason": "came back empty before", "aoi": aoi},
            )
            return ToolResult(
                f"{modality}, day {day}, this area: already came back empty; try another day or move "
                "the area (nothing used)"
            )
        if self.n_pictures >= self.budget:
            return ToolResult(f"all {self.budget} pictures used: answer now")
        lat, lon, r, he, hn = box
        body = {
            "session_id": self.sid,
            "modality": src,
            "lat": lat,
            "lon": lon,
            "radius_m": r,
            "time": date,
            **({"half_e_m": he, "half_n_m": hn} if he is not None else {}),
        }
        res = self.b.call("POST", f"/api/pair/{self.code}/request", body)
        self.requests.append(
            {"modality": src, "time": date, "box": box, "status": res.get("status"), "reason": res.get("reason")}
        )
        if res.get("status") != "ok":
            reason = guidance.generic(re.sub(r"^[A-Za-z]+: ", "", res.get("reason") or "no data"))[:140]
            return ToolResult(f"{modality} on day {day}: nothing came back ({reason}); not counted")
        p = Picture(
            f"p{self.n_pictures + 1}",
            src,
            self.frame.offset(res["day"]),
            self.b.raw(res["image_url"]),
            res["grid"],
            res["corners"],
            box,
            res.get("gsd_m") or res.get("requested_gsd_m"),
        )
        self.pictures.append(p)
        return ToolResult(self._caption(p), [p.png] if return_image else [])

    def view_map(
        self,
        east_km: float,
        north_km: float,
        width_km: float,
        height_km: float,
        day: int,
        modalities: list[str] | None = None,
    ) -> ToolResult:
        if not (width_km > 0 and height_km > 0):
            raise ValueError("width_km and height_km must be positive")
        mods = modalities or guidance.MODALITIES
        bad = self._unknown(mods)
        if bad:
            return ToolResult(bad)
        lat, lon = self.frame.to_latlon(east_km, north_km)
        v = mapview.View(lat, lon, width_km, height_km, self.view_max_px)
        # the day's pictures of the chosen sensors, in the order received; sensors named later lie on top
        order = {guidance.SOURCE[m]: i for i, m in enumerate(mods)}
        shown = sorted(
            (p for p in self.pictures if p.day == int(day) and p.modality in order and mapview.overlaps(v, p.corners)),
            key=lambda p: (order[p.modality], int(p.id[1:])),
        )
        vid = f"m{len(self.views) + 1}"
        self.views[vid] = v
        self._log(
            "set_view",
            {
                "lat": lat,
                "lon": lon,
                "zoom": None,
                **mapview.view_args(v),
                "time": self.frame.date(int(day)),
                "modalities": [guidance.SOURCE[m] for m in mods],
                "view": vid,
            },
        )
        png = mapview.render(v, [(p.png, p.corners) for p in shown], (self.frame.lat0, self.frame.lon0))
        k = v.px_w / width_km
        text = (
            f"map {vid}: day {day}, centre {east_km:g} km east, {north_km:g} km north, "
            f"{width_km:g} x {height_km:g} km, "
            f"{v.px_w} x {v.px_h} px ({1000 / k:.0f} m per pixel at the centre); the blue dot is the start point; "
            + (f"showing {', '.join(p.id for p in shown)}" if shown else "no picture of that day lies in this area")
        )
        return ToolResult(text, [png])

    def answer(
        self,
        cause_class: str,
        day_from: int,
        day_to: int | None = None,
        location: dict | None = None,
        confidence: int | None = None,
    ) -> ToolResult:
        if cause_class not in self.options:
            return ToolResult(f"unknown cause {cause_class}; the options are {', '.join(self.options)}")
        pin = None
        if cause_class != "cannot_tell":
            if not location:
                return ToolResult("a location is required unless you answer cannot_tell")
            try:
                lat, lon = self._locate(location)
            except (KeyError, ValueError) as e:
                return ToolResult(f"bad location: {e}")
            pin = {"lat": lat, "lon": lon}
            self._log("place_pin", pin)
        d0, d1 = sorted((int(day_from), int(day_to if day_to is not None else day_from)))
        self.b.call(
            "POST",
            f"/api/pair/{self.code}/answer",
            {
                "session_id": self.sid,
                "cause_class": cause_class,
                "pin": pin,
                "day_from": self.frame.date(d0),
                "day_to": self.frame.date(d1),
                "confidence": confidence,
            },
        )
        rv = self.b.call("POST", f"/api/pair/{self.code}/reveal", {"session_id": self.sid})
        self.score = rv["score"]  # for the caller; the model is not told the verdict
        return ToolResult("answer submitted", done=True)

    def no_answer(self) -> None:
        """Close a case the model did not answer: submitted with no cause, pin or day. The vote line then reads
        "cause_class": null, which no human vote has (the UI requires a choice), so it is told apart from a chosen
        cannot_tell; it is scored as cannot_tell."""
        self.b.call(
            "POST",
            f"/api/pair/{self.code}/answer",
            {"session_id": self.sid, "cause_class": None, "pin": None, "day_from": None, "day_to": None},
        )
        self.score = self.b.call("POST", f"/api/pair/{self.code}/reveal", {"session_id": self.sid})["score"]

    def _locate(self, loc: dict) -> tuple[float, float]:
        """{east_km, north_km} | {image: "p3", x, y} (a pixel of a picture) | {image: "m2", x, y} (a pixel of a map)."""
        if "image" in loc:
            ref, x, y = str(loc["image"]), float(loc["x"]), float(loc["y"])
            if ref in self.views:
                lon, lat = self.views[ref].to_lonlat(x, y)
                return lat, lon
            p = next((q for q in self.pictures if q.id == ref), None)
            if p is None:
                raise ValueError(f"no picture or map {ref}")
            lon, lat = pixel_to_lonlat(p.grid, x, y)
            return lat, lon
        return self.frame.to_latlon(float(loc["east_km"]), float(loc["north_km"]))

    def call(self, name: str, args: dict[str, Any], return_image: bool = True) -> ToolResult:
        """Run a tool by name with the tool schemas' arguments (tools.py)."""
        try:
            if name == "list_days":
                return self.list_days(
                    args["modalities"],
                    args["east_km"],
                    args["north_km"],
                    args["width_km"],
                    args["height_km"],
                    args["from_day"],
                    args["to_day"],
                )
            if name == "fetch_image":
                return self.fetch_image(
                    args["modality"],
                    args["east_km"],
                    args["north_km"],
                    args["width_km"],
                    args["height_km"],
                    args["day"],
                    return_image,
                )
            if name == "view_map":
                return self.view_map(
                    args["east_km"],
                    args["north_km"],
                    args["width_km"],
                    args["height_km"],
                    args["day"],
                    args.get("modalities"),
                )
            if name == "answer":
                return self.answer(
                    args["cause_class"],
                    args["day_from"],
                    args.get("day_to"),
                    args.get("location"),
                    args.get("confidence"),
                )
        except (KeyError, TypeError, ValueError) as e:
            return ToolResult(f"bad arguments for {name}: {e}")
        return ToolResult(f"unknown tool {name}; the tools are list_days, fetch_image, view_map, answer")
