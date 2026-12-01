"""FastAPI app: redacted pairs, requests, answers, reveal, images, session logs. Blindness is enforced here."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import io
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from .config import MODALITIES, MODALITY_CUTOFF, MODALITY_LABEL, NATIVE_GSD_M, Config, load_config
from .data import cause_options, code_of, load_dataset, start_of
from .geometry import footprint_bounds, footprint_geojson, rect_polygon, rect_window, square_polygon, sub_grid
from .providers import FetchResult, ImageRequest, NoData, make_provider
from .providers.fetcher import effective_gsd_m
from .scoring import is_solved
from .scoring import score as compute_score
from .session import SessionStore, n_counted
from .stats import Benchmark, BestBook
from .votes import append_vote


class LogIn(BaseModel):
    event_id: str | None = None
    action: str
    args: dict[str, Any] = {}
    result: Any = None


class RequestIn(BaseModel):
    """A request is a square (centre + half-side), the model's own tool schema. A player may draw any rectangle:
    `half_e_m` / `half_n_m` (half-width east-west, half-height north-south) make the server fetch the enclosing
    square and serve only the rectangle out of it."""

    session_id: str
    modality: str
    lat: float
    lon: float
    radius_m: float
    time: str
    half_e_m: float | None = None
    half_n_m: float | None = None


class AnswerIn(BaseModel):
    """The answer: one cause class, ONE point, and a time WINDOW (day_from..day_to, inclusive; one day when equal).
    `day` alone is accepted for old clients and means a one-day window."""

    session_id: str
    cause_class: str | None = None
    pin: dict[str, float] | None = None
    day: str | None = None
    day_from: str | None = None
    day_to: str | None = None
    confidence: int | None = None  # the player's own confidence in this answer, 1 (a guess) .. 10 (certain)


class SessionIn(BaseModel):
    session_id: str


class NameIn(BaseModel):
    name: str


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()
    ds = load_dataset(cfg)
    provider = make_provider(cfg, ds)
    sessions = SessionStore(cfg.log_dir)
    tokens = TokenStore(cfg.cache_dir)
    bench = Benchmark(cfg.log_dir / "benchmark.json", cfg.log_dir)
    best_book = BestBook(cfg.log_dir / "best.json", cfg.log_dir)
    fetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="fetch")
    lookup_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="lookup")
    # cases open right now (an attempt started and not yet confirmed or skipped): event_id -> {session: last activity}.
    # Used so "next" spreads players over different cases. An open with no activity for OPEN_TTL_S is forgotten.
    OPEN_TTL_S = 20 * 60
    open_now: dict[str, dict[str, float]] = {}

    def touch_open(eid: str, sid: str) -> None:
        open_now.setdefault(eid, {})[sid] = time.monotonic()

    def close_open(eid: str, sid: str) -> None:
        open_now.get(eid, {}).pop(sid, None)

    def opened_by_others(eid: str, sid: str) -> bool:
        now = time.monotonic()
        return any(s != sid and now - t < OPEN_TTL_S for s, t in open_now.get(eid, {}).items())

    def case_status(eid: str, sid: str) -> dict[str, Any]:
        """What a player may know about a case before solving it: is someone on it right now, has anyone tried it,
        has anyone solved it. Counts only, never anything about the answer."""
        s = bench.view(eid) or {}
        tries, solved = int(s.get("tries") or 0), int(s.get("solved") or 0)
        return {
            "opened": opened_by_others(eid, sid),
            "attempted": tries > 0,
            "solved": solved > 0,
            "unsolved": tries > 0 and solved == 0,
            "tries": tries,
        }

    app = FastAPI(title="GeoSeek Explorer")
    app.state.cfg, app.state.ds, app.state.provider, app.state.sessions = cfg, ds, provider, sessions
    pair_clock: dict[tuple[str, str], float] = {}  # (session, event) -> wall-clock start
    fetch_wait: dict[tuple[str, str], float] = {}  # (session, event) -> seconds spent waiting on fetches

    # ------------------------------------------------------------------------------------ helpers
    def rec(event_id: str) -> dict:
        try:
            return ds.get(event_id)
        except KeyError as e:
            raise HTTPException(404, "no such record") from e

    def eid_of(key: str) -> str:
        try:
            return ds.resolve(key)
        except KeyError as e:
            raise HTTPException(404, "no such record") from e

    def coded(state: dict) -> dict:
        """Session state for the browser: keyed by case code, never by event id."""
        # copies throughout: `current` is the same object as one pending entry, so coding in place would code it twice
        out = dict(state)
        out["played"] = {code_of(eid): v for eid, v in state["played"].items()}
        out["attempts"] = {code_of(eid): v for eid, v in state["attempts"].items()}
        out["pending"] = {code_of(k): {**v, "event_id": code_of(v["event_id"])} for k, v in state["pending"].items()}
        if state.get("current"):
            out["current"] = {**state["current"], "event_id": code_of(state["current"]["event_id"])}
        return out

    def sess(sid: str) -> str:
        if not sid or not sessions.exists(sid):
            raise HTTPException(404, "no such session")
        return sid

    def named(sid: str) -> str:
        """Playing needs a reviewer name: it is what every verdict is filed under (votes, bests, benchmark)."""
        sid = sess(sid)
        if not sessions.state(sid).get("name"):
            raise HTTPException(409, "name required: type your name on the list page before playing")
        return sid

    def revealed(sid: str, event_id: str) -> bool:
        """The pair's latest attempt in this session ended in a reveal (and no retry is open)."""
        st = sessions.state(sid)
        return event_id not in st["pending"] and st["played"].get(event_id, {}).get("action") == "reveal"

    def attempt_open(sid: str, event_id: str) -> dict | None:
        return sessions.state(sid)["pending"].get(event_id)

    def period_public(p: dict, redacted: bool) -> dict[str, Any]:
        """Before reveal only the anchor point of each period is sent; the footprint comes with the reveal."""
        out: dict[str, Any] = {"from": p["from"], "to": p["to"], "lat": p["lat"], "lon": p["lon"]}
        if not redacted:
            out["footprint"] = footprint_geojson(p)
            out["bounds"] = footprint_bounds(p)
        return out

    def side_days(r: dict, side: str) -> dict[str, dict[str, Any]]:
        """{modality: {day: DayInfo}} merged over the side's periods: the record's own list, made for its area. For
        the strip sensors (Sentinel-2, Landsat, Sentinel-1) the page takes "scene / no scene" from the live catalogue
        over the player's box and shows these days only as "listed near the starting area"."""
        out: dict[str, dict[str, Any]] = {m: {} for m in MODALITIES}
        for i, _p in enumerate(r[side]["track"]):
            for m in MODALITIES:
                for d in provider.list_days(r, side, i, m):
                    cur = out[m].get(d.day)
                    if cur is None or d.in_window:
                        out[m][d.day] = {
                            "coverage": d.coverage,
                            "cloud": d.cloud,
                            "n_scenes": d.n_scenes,
                            "in_window": d.in_window,
                            "fetchable": d.fetchable,
                            "period": i,
                        }
        return out

    def side_public(r: dict, side: str) -> dict[str, Any]:
        """The whole side, as sent after the reveal."""
        s = r[side]
        return {
            "description_no_context": s["description_no_context"],
            "time_start": s["time_start"],
            "time_end": s["time_end"],
            "track": [period_public(p, False) for p in s["track"]],
            "days": side_days(r, side),
        }

    def effect_brief(r: dict) -> dict[str, Any]:
        """What the player is told about the effect: ONE point and ONE day ("X was seen here on this day"), its
        description, and which days have scenes. The effect's window and its other observations are not part of the
        protocol and arrive with the reveal."""
        e = r["effect"]
        st = start_of(r)  # the start point and day from the start-points file (the models' start), not the record
        return {
            "description_no_context": e["description_no_context"],
            "day": st["day"],
            "anchor": {"lat": st["lat"], "lon": st["lon"]},
            "days": brief_days(st),
        }

    def brief_days(st: dict) -> dict[str, dict[str, Any]]:
        """Days with scenes for the strip sensors over the whole scrubber window, from the live catalogue around the
        start point. Not the record's effect listing: its span was cut per cause (class-specific padding) and so
        told the cause type and timing. MODIS / VIIRS are daily and are not listed. A failed catalogue
        search leaves that sensor out (unknown), never empty (no scenes)."""
        d0 = dt.date.fromisoformat(st["day"])
        pad_b, pad_a = cfg.scrubber_pad_days
        t0, t1 = (d0 - dt.timedelta(days=pad_b)).isoformat(), (d0 + dt.timedelta(days=pad_a)).isoformat()
        out: dict[str, dict[str, Any]] = {}
        for m in ("sentinel2_rgb", "sentinel1_sar", "landsat_rgb"):
            try:
                av = provider.availability(m, st["lat"], st["lon"], cfg.brief_listing_radius_km * 1000.0, t0, t1)
            except LookupError:
                continue
            out[m] = {
                d: {"coverage": 100.0 if v.get("n_scenes") else 0.0, "cloud": v.get("cloud"),
                    "n_scenes": int(v.get("n_scenes") or 0), "fetchable": bool(v.get("n_scenes"))}
                for d, v in sorted(av.items())
            }
        return out

    def brief(r: dict) -> dict[str, Any]:
        """The redacted record: only what a player may see before reveal."""
        opts = cause_options(ds, cfg, r)
        random.Random(r["event_id"]).shuffle(opts)
        day = dt.date.fromisoformat(start_of(r)["day"])
        pad_b, pad_a = cfg.scrubber_pad_days
        t0, t1 = (day - dt.timedelta(days=pad_b)).isoformat(), (day + dt.timedelta(days=pad_a)).isoformat()
        return {
            "code": code_of(r["event_id"]),
            "effect_class": r["effect_class"],
            "effect": effect_brief(r),
            "cause_options": opts + [{"slug": "cannot_tell", "label": "cannot tell", "definition": ""}],
            "scrubber": {"from": t0, "to": t1},
        }

    def reveal_block(r: dict) -> dict[str, Any]:
        c = r["cause"]
        src = r.get("_source")
        return {
            "event_id": r["event_id"],
            "title": r["title"],
            "source_url": r["source_url"],
            "cause_class": r["cause_class"],
            "cause_class_raw": r["cause_class"],
            "data_type": r.get("data_type"),
            "human_verification": r.get("human_verification"),
            "cause": {
                **side_public(r, "cause"),
                "description": c["description"],
                "anchor_place": c.get("anchor_place"),
                "anchor_context": c.get("anchor_context"),
            },
            "effect": {
                "description": r["effect"]["description"],
                "anchor_place": r["effect"].get("anchor_place"),
                "anchor_context": r["effect"].get("anchor_context"),
                "time_start": r["effect"]["time_start"],
                "time_end": r["effect"]["time_end"],
                "track": [period_public(p, False) for p in r["effect"]["track"]],
            },
            "start": start_of(r),  # where and when the player started (shown with the answer)
            "source_block": src,
        }

    def serve_result(res: FetchResult) -> dict[str, Any]:
        tok = tokens.register(res.path, res.window)
        d = res.public()
        d["image_url"] = f"/api/image/{tok}.png"
        d["status"] = "ok"
        return d

    # ------------------------------------------------------------------------------------ config & lists
    @app.get("/api/config")
    def get_config():
        return {
            "provider": provider.name,
            "mode": cfg.mode,
            "modalities": MODALITIES,
            "labels": MODALITY_LABEL,
            "native_gsd_m": NATIVE_GSD_M,
            "cutoffs": MODALITY_CUTOFF,
            "max_px": cfg.max_px,
            "basemap": {
                "tiles": cfg.basemap_tiles,
                "subdomains": cfg.basemap_subdomains,
                "attribution": cfg.basemap_attribution,
            },
            "scrubber_pad_days": list(cfg.scrubber_pad_days),
        }

    def filtered(effect_class, cause_class, split, data_type, played, sid) -> list[dict]:
        # played = the player gave a verdict on it; a case only skipped is still unplayed and comes back
        mine = sessions.state(sid)["played"] if sid and sessions.exists(sid) else {}
        played_ids = {eid for eid, p in mine.items() if p.get("verdicts")}
        pp = bench.per_pair()
        rows = []
        for eid in ds.order:
            r = ds.records[eid]
            if effect_class and r["effect_class"] != effect_class:
                continue
            if cause_class and r["cause_class"] != cause_class:
                continue
            if split and r["_split"] != split:
                continue
            if data_type and data_type != "any" and r.get("data_type") != data_type:
                continue
            is_played = eid in played_ids
            if played == "played" and not is_played or played == "unplayed" and is_played:
                continue
            rows.append(
                {
                    "code": code_of(eid),
                    "effect_class": r["effect_class"],
                    "day": start_of(r)["day"],
                    "played": is_played,
                    "stats": pp.get(eid),
                    "opened": opened_by_others(eid, sid),
                }
            )
        # shown in a fixed shuffled order (by case code, a hash), so neighbours are not cases of the same kind;
        # the data file keeps its own order
        rows.sort(key=lambda x: x["code"])
        return rows

    @app.get("/api/records")
    def list_records(
        effect_class: str = "",
        cause_class: str = "",
        split: str = "",
        data_type: str = "any",
        played: str = "",
        session_id: str = "",
    ):
        """All test cases by default. `split` and `data_type` still filter (for our own use) but are never part
        of what is sent: the public must not know the review outcome of a case."""
        rows = filtered(effect_class, cause_class, split, data_type, played, session_id)
        causes = sorted(
            {r["cause_class"] for r in ds.records.values() if not effect_class or r["effect_class"] == effect_class}
        )
        return {
            "rows": rows,
            "n_total": len(ds.records),
            "filters": {
                "effect_classes": sorted({r["effect_class"] for r in ds.records.values()}),
                "cause_classes": causes,
            },
        }

    @app.get("/api/stats")
    def get_stats():
        """The human benchmark: the numbers in benchmark.json, per case and overall."""
        return {"pairs": bench.per_pair(), "overall": bench.overall()}

    @app.get("/api/records/random")
    def random_record(
        effect_class: str = "", cause_class: str = "", split: str = "", data_type: str = "any", session_id: str = ""
    ):
        rows = filtered(effect_class, cause_class, split, data_type, "unplayed", session_id)

        # Priority, across all players: 1. nobody has tried it, 2. tried but nobody solved it (fewest tries first),
        # 3. solved by someone. Within a tier, cases another player has open right now come last, so players at the
        # same time get different cases. Never a case this player already gave a verdict on (`filtered`); a case
        # they only skipped comes back. A random one among the best.
        def tries(r: dict) -> int:
            return int((r.get("stats") or {}).get("tries") or 0)

        def solved(r: dict) -> bool:
            return int((r.get("stats") or {}).get("solved") or 0) > 0

        if not rows:
            raise HTTPException(404, "nothing left: you gave a verdict on every case matching your filters")
        tiers = [
            ("untried", [r for r in rows if tries(r) == 0]),
            ("unsolved", [r for r in rows if tries(r) > 0 and not solved(r)]),
            ("solved", [r for r in rows if solved(r)]),
        ]
        tier, pool = next((t, p) for t, p in tiers if p)
        free = [r for r in pool if not r["opened"]] or pool
        least = min(tries(r) for r in free)
        pick = random.choice([r for r in free if tries(r) == least])
        return {
            "code": pick["code"],
            "tier": tier,
            "untried_left": len(tiers[0][1]),
            "unsolved_left": len(tiers[1][1]),
            "opened_by_others": pick["opened"],
        }

    # ------------------------------------------------------------------------------------ sessions

    @app.post("/api/session")
    def new_session():
        return {"session_id": sessions.create()}

    @app.get("/api/session/{sid}")
    def get_session(sid: str):
        return coded(sessions.state(sess(sid)))

    @app.get("/api/best")
    def best_for_name(name: str):
        """A reviewer's best attempt per case across all their sessions (keyed by case code for the browser)."""
        return {"name": name, "best": {code_of(eid): v for eid, v in best_book.for_name(name).items()}}

    @app.get("/api/code/{event_id}")
    def case_code(event_id: str):
        """The case code of a known event id (for links written with the real id, which the caller already knows)."""
        return {"code": code_of(eid_of(event_id))}

    @app.post("/api/session/import")
    async def import_session(request: Request):
        """Resume progress on another browser: upload a log exported earlier; a new session id is returned."""
        body = (await request.body()).decode("utf-8", errors="replace")
        if len(body) > 50_000_000:
            raise HTTPException(413, "log too large")
        try:
            sid, n = sessions.import_lines(body)
        except ValueError as e:
            raise HTTPException(400, f"not a GeoSeek session log: {e}") from e
        return {"session_id": sid, "lines": n, "state": coded(sessions.state(sid))}

    @app.post("/api/session/{sid}/name")
    def set_name(sid: str, body: NameIn):
        """The reviewer's name: optional, no account. It labels the votes file and lets the session be found again."""
        name = body.name.strip()[:64]
        if not name:
            raise HTTPException(400, "empty name")
        had_name = sessions.state(sess(sid)).get("name")
        sessions.append(sid, None, "set_name", {"name": name}, None)
        claimed = 0
        if not had_name:  # played first, named later: the anonymous verdicts of this session become the player's
            for row in sessions.attempt_rows(sid):
                if row["outcome"] != "reveal":
                    continue
                sc = row["score"] or {
                    "class_correct": row["class_correct"],
                    "pin_km": row["pin_km"],
                    "day_error_days": row["day_error_days"],
                    "n_requests": row["n_requests"],
                    "answered": row["answer"] is not None,
                }
                try:
                    append_vote(
                        cfg.votes_dir,
                        name,
                        row["event_id"],
                        row["attempt"],
                        row["answer"],
                        sc,
                        sid,
                        row["attempt"] == 1,
                        claimed_from="anonymous",
                        t=row["finished_at"],
                    )
                except OSError as e:
                    logging.getLogger("geoseek").warning("claimed vote not written: %s", e)
                best_book.record(name, row["event_id"], row["attempt"], sc, row["answer"], sid, row["finished_at"])
                claimed += 1
            best_book.claim(sid, name)  # drop any anonymous:<sid> entries made live before the name came
            bench.claim(sid, name)
        return {"session_id": sid, "name": name, "claimed": claimed}

    @app.get("/api/sessions/by-name")
    def session_by_name(name: str):
        """Resume on another browser: the latest session that carries this name."""
        sid = sessions.find_by_name(name)
        if not sid:
            raise HTTPException(404, f"no session named {name!r}")
        return coded(sessions.state(sid))

    @app.get("/api/session/{sid}/attempts")
    def session_attempts(sid: str):
        """Your history: one row per finished attempt, newest first (the same data the export file holds)."""
        rows = sessions.attempt_rows(sess(sid))
        for row in rows:
            row["code"] = code_of(row.pop("event_id"))
        return {"session_id": sid, "attempts": rows}

    @app.get("/api/session/{sid}/export")
    def export_session(sid: str):
        return FileResponse(sessions.path(sess(sid)), media_type="application/x-ndjson", filename=f"{sid}.jsonl")

    @app.post("/api/session/{sid}/log")
    def client_log(sid: str, body: LogIn):
        if body.action not in (
            "toggle_layer",
            "set_time",
            "set_view",
            "place_pin",
            "select_modality",
            "set_square",
            "set_window",
            "set_range",
            "bring_to_front",
            "set_fetched_only",
            "open_state",
            "select_cause",
            "request_skipped",
            "visibility",
            "show_help",
            "show_guide",
        ):
            raise HTTPException(400, "not a client-logged action")
        # the browser only knows the case code; the log keys every line of an episode by the real event id
        eid = eid_of(body.event_id) if body.event_id else None
        return sessions.append(sess(sid), eid, body.action, body.args, body.result)

    # ------------------------------------------------------------------------------------ the pair
    @app.get("/api/pair/{event_id}")
    def open_pair(event_id: str, session_id: str = "", retry: int = 0):
        """The redacted brief. `retry=1` on a pair already confirmed starts a new attempt (counted only personally)."""
        r = rec(event_id)
        event_id = r["event_id"]  # the path may carry the case code
        sid = named(session_id)
        b = brief(r)
        st = sessions.state(sid)
        pend = st["pending"].get(event_id)
        # a new attempt starts when the pair was never played, when a retry is asked for, or when the last attempt was
        # a skip (a skipped case reopened is played again; only a confirmed verdict locks the case)
        skipped_last = pend is None and st["played"].get(event_id, {}).get("action") == "skip"
        if pend is None and (event_id not in st["played"] or retry or skipped_last):
            n = st["played"].get(event_id, {}).get("attempts", 0) + 1
            sessions.append(
                sid, event_id, "open_pair", {"attempt": n}, {"effect_class": r["effect_class"], "start": start_of(r)}
            )
            pair_clock[(sid, event_id)] = time.monotonic()
            fetch_wait[(sid, event_id)] = 0.0
        elif pend is not None and st["current"] is not None and st["current"]["event_id"] != event_id:
            sessions.append(
                sid,
                event_id,
                "open_pair",
                {"attempt": pend["n"], "reopened": True},
                {"effect_class": r["effect_class"], "start": start_of(r)},
            )
        st = sessions.state(sid)
        pend = st["pending"].get(event_id, {})
        b["requests"] = [{**q["args"], "result": q["result"], "t": q["t"]} for q in pend.get("requests", [])]
        if not pend and revealed(sid, event_id):  # verdict in: the attempt's pictures and any review fetches
            last = sessions.last_attempt(sid, event_id) or {}
            b["requests"] = [{**q["args"], "result": q["result"], "t": q["t"]} for q in last.get("requests", [])] + [
                {**q["args"], "result": q["result"], "t": q["t"], "review": True} for q in last.get("review", [])
            ]
        b["answer"] = pend.get("answer")
        b["attempt"] = pend.get("n") or st["played"].get(event_id, {}).get("attempts", 0)
        b["attempts_done"] = st["played"].get(event_id, {}).get("attempts", 0)
        b["status"] = case_status(event_id, sid)
        if event_id in st["pending"]:
            touch_open(event_id, sid)
        if revealed(sid, event_id):
            b["reveal"] = reveal_block(r)
            b["last_score"] = st["played"][event_id]["score"]
            b["last_answer"] = st["played"][event_id]["answer"]
        return b

    @app.get("/api/pair/{event_id}/availability")
    def availability(
        event_id: str,
        session_id: str,
        lat: float,
        lon: float,
        radius_m: float,
        start: str,
        end: str,
        modalities: str = "",
    ):
        """Catalogue scenes per day over the square and the scrubber span: a lookup, not a request, so not logged.
        `modalities` (comma list) restricts the answer, so the browser can ask per sensor and show each as it lands."""
        rec(event_id)
        event_id = eid_of(event_id)
        sess(session_id)
        for d in (start, end):
            dt.date.fromisoformat(d)
        mods = [m for m in modalities.split(",") if m in MODALITIES] or list(MODALITIES)
        # the sensors' catalogues are independent: searched at the same time, not one after another
        futs = {m: lookup_pool.submit(provider.availability, m, lat, lon, radius_m, start, end) for m in mods}
        out: dict[str, dict] = {}
        for m, f in futs.items():
            try:
                out[m] = f.result()
            except LookupError as e:  # left out: the browser keeps that sensor's days "unknown" (requestable)
                logging.getLogger("geoseek").warning("%s", e)
        return out

    @app.get("/api/resolution")
    def resolution(modality: str, radius_m: float):
        if modality not in MODALITIES:
            raise HTTPException(400, "unknown modality")
        g = effective_gsd_m(modality, radius_m, cfg.max_px)
        return {
            "modality": modality,
            "radius_m": radius_m,
            "gsd_m": g,
            "native_gsd_m": NATIVE_GSD_M[modality],
            "px": int(round(2 * radius_m / g)),
            "max_px": cfg.max_px,
        }

    @app.post("/api/pair/{event_id}/request")
    def request_image(event_id: str, body: RequestIn):
        rec(event_id)
        event_id = eid_of(event_id)
        sid = named(body.session_id)
        if body.modality not in MODALITIES:
            raise HTTPException(400, "unknown modality")
        review = attempt_open(sid, event_id) is None  # after the verdict: fetch to review, logged apart, not counted
        if review and not revealed(sid, event_id):
            raise HTTPException(409, "no open attempt on this pair: open it (or retry it) first")
        try:
            dt.date.fromisoformat(body.time)
        except ValueError as e:
            raise HTTPException(400, "time must be YYYY-MM-DD") from e
        if not (1 <= body.radius_m <= 2_000_000):
            raise HTTPException(400, "radius_m out of range")
        rect: tuple[float, float] | None = None
        if body.half_e_m is not None or body.half_n_m is not None:
            he, hn = float(body.half_e_m or body.radius_m), float(body.half_n_m or body.radius_m)
            if not (1 <= he <= 2_000_000 and 1 <= hn <= 2_000_000):
                raise HTTPException(400, "rectangle out of range")
            body.radius_m = max(body.radius_m, he, hn)  # the fetched square must contain the rectangle
            if he < body.radius_m or hn < body.radius_m:
                rect = (he, hn)
        req = ImageRequest(body.modality, body.lat, body.lon, body.radius_m, body.time)
        t0 = time.monotonic()
        fut = fetch_pool.submit(provider.fetch, req)
        try:
            res = fut.result(timeout=cfg.fetch_timeout_s)
        except concurrent.futures.TimeoutError:
            res = NoData(reason=f"timed out after {cfg.fetch_timeout_s}s (the archive did not answer in time)")
        except Exception as e:  # a provider bug must still give the player an answer and a log line
            res = NoData(reason=f"{type(e).__name__}: {str(e)[:4000]}")
        waited = time.monotonic() - t0
        fetch_wait[(sid, event_id)] = fetch_wait.get((sid, event_id), 0.0) + waited
        gsd = effective_gsd_m(body.modality, body.radius_m, cfg.max_px)
        if isinstance(res, NoData):
            result: dict[str, Any] = {"status": "no_data", "reason": res.reason, "requested_gsd_m": gsd}
        else:
            if rect is not None:  # serve the player's rectangle out of the fetched square
                win = rect_window(res.grid, body.lat, body.lon, rect[0], rect[1])
                if win is not None:
                    if res.window is not None:  # the file was already a crop: compose the two windows
                        wx0, wy0 = res.window[0], res.window[1]
                        full = (wx0 + win[0], wy0 + win[1], wx0 + win[2], wy0 + win[3])
                    else:
                        full = win
                    res = dataclasses.replace(res, grid=sub_grid(res.grid, win), window=full)
            result = serve_result(res)
            result["requested_gsd_m"] = gsd
        if rect is not None:
            result["aoi"] = rect_polygon(body.lat, body.lon, rect[0], rect[1])
            result["area_km2"] = round(4 * rect[0] * rect[1] / 1e6, 2)
        else:
            result["aoi"] = square_polygon(body.lat, body.lon, body.radius_m)
            result["area_km2"] = round(4 * body.radius_m * body.radius_m / 1e6, 2)
        if result["status"] == "ok":  # pixels served: the other cost measure (a coarse sensor is cheaper per km²)
            result["pixels"] = int(result["grid"]["width"]) * int(result["grid"]["height"])
        args = req.args()  # exactly the model's schema; a drawn rectangle is recorded next to it
        if rect is not None:
            args["rect_half_m"] = [rect[0], rect[1]]
        logged = dict(result)
        logged["fetch_wait_s"] = round(waited, 3)
        line = sessions.append(sid, event_id, "review_image" if review else "request_image", args, logged)
        last = sessions.last_attempt(sid, event_id) or {}
        return {
            **result,
            "t": line["t"],
            "review": review,
            "counted": (not review) and result["status"] == "ok",
            "n_requests": n_counted(last.get("requests", [])),
        }

    @app.post("/api/pair/{event_id}/answer")
    def answer(event_id: str, body: AnswerIn):
        rec(event_id)
        event_id = eid_of(event_id)
        sid = named(body.session_id)
        if attempt_open(sid, event_id) is None:
            raise HTTPException(409, "no open attempt on this pair: open it (or retry it) first")
        d0 = body.day_from or body.day
        d1 = body.day_to or d0
        if d0 and d1 and d1 < d0:
            d0, d1 = d1, d0
        for d in (d0, d1):
            if d:
                try:
                    dt.date.fromisoformat(d)
                except ValueError as e:
                    raise HTTPException(400, "days must be YYYY-MM-DD") from e
        # `day` is kept (= start of the window) so older readers of the logs keep working
        if body.confidence is not None and not 1 <= body.confidence <= 10:
            raise HTTPException(400, "confidence must be 1..10")
        args = {
            "cause_class": body.cause_class,
            "pin": body.pin,
            "day": d0,
            "day_from": d0,
            "day_to": d1,
            "confidence": body.confidence,
        }
        sessions.append(sid, event_id, "answer", args, None)
        return {"ok": True}

    @app.post("/api/pair/{event_id}/reveal")
    def reveal(event_id: str, body: SessionIn):
        r = rec(event_id)
        event_id = r["event_id"]  # the path may carry the case code
        sid = named(body.session_id)
        st = sessions.state(sid)
        cur = st["pending"].get(event_id)
        if cur is None:
            if revealed(sid, event_id):  # already confirmed: return the verdict again, change nothing
                return {
                    "score": st["played"][event_id]["score"],
                    "reveal": reveal_block(r),
                    "stats": bench.view(event_id),
                    "attempt": st["played"][event_id]["attempts"],
                    "counted": False,
                }
            raise HTTPException(409, "pair is not open in this session")
        ans = cur["answer"]
        n_req = n_counted(cur["requests"])
        sc = compute_score(r, r["cause_class"], ans, n_req)
        # cost beyond the count: the same ground can be covered in 1 or 1000 requests, so the area asked (km², over
        # the requests that returned a picture) and the pixels served are kept next to n_requests for later scoring
        got = [
            q["result"]
            for q in cur["requests"]
            if isinstance(q.get("result"), dict) and q["result"].get("status") == "ok"
        ]
        sc["area_km2"] = round(sum(float(x.get("area_km2") or 0) for x in got), 1)
        sc["pixels"] = int(sum(int(x.get("pixels") or 0) for x in got))
        t_start = pair_clock.pop((sid, event_id), None)
        timing = {
            "wall_clock_s": round(time.monotonic() - t_start, 3) if t_start else None,
            "fetch_wait_s": round(fetch_wait.pop((sid, event_id), 0.0), 3),
        }
        # the FIRST VERDICT on the case counts globally (skips before it do not make it a retry)
        first = not any(x["finished"] == "reveal" for x in st["attempts"].get(event_id, []) if x is not cur)
        close_open(event_id, sid)
        line = sessions.append(
            sid, event_id, "reveal", {"attempt": cur["n"]}, {"score": sc, "timing": timing, "counted": first}
        )
        if first:  # retries know the answer: personal practice, never the global benchmark
            bench.record(event_id, sc, st.get("name"), sid, line["t"])
        try:  # the vote itself, appended to the reviewer's file the moment it is cast
            append_vote(cfg.votes_dir, st.get("name"), event_id, cur["n"], ans, sc, sid, first)
        except OSError as e:
            logging.getLogger("geoseek").warning("vote not written: %s", e)
        improved = best_book.record(st.get("name"), event_id, cur["n"], sc, ans, sid, line["t"])
        return {
            "score": sc,
            "reveal": reveal_block(r),
            "stats": bench.view(event_id),
            "attempt": cur["n"],
            "counted": first,
            "solved": is_solved(sc),
            "personal_best": improved,
        }

    @app.post("/api/pair/{event_id}/skip")
    def skip(event_id: str, body: SessionIn):
        rec(event_id)
        event_id = eid_of(event_id)
        sid = named(body.session_id)
        t_start = pair_clock.pop((sid, event_id), None)
        timing = {
            "wall_clock_s": round(time.monotonic() - t_start, 3) if t_start else None,
            "fetch_wait_s": round(fetch_wait.pop((sid, event_id), 0.0), 3),
        }
        cur = attempt_open(sid, event_id)
        if cur is None:
            return {"ok": True, "skipped": False}
        close_open(event_id, sid)
        sessions.append(sid, event_id, "skip", {"attempt": cur["n"]}, {"timing": timing})
        return {"ok": True, "skipped": True}

    # ------------------------------------------------------------------------------------ images
    @app.get("/api/image/{token}.png")
    def image(token: str, full: int = Query(0)):
        ent = tokens.get(token)
        if not ent:
            raise HTTPException(404, "unknown image")
        path, window = Path(ent["path"]), ent["window"]
        if not path.exists():
            raise HTTPException(404, "image gone")
        if window is None and path.suffix.lower() == ".png":
            return FileResponse(path, media_type="image/png")
        with Image.open(path) as src:
            im = src.convert("RGB")
            if window is not None:
                im = im.crop(tuple(window))
            buf = io.BytesIO()
            if path.suffix.lower() in (".jpg", ".jpeg"):  # a review sheet: keep it JPEG, it is already lossy
                im.save(buf, format="JPEG", quality=92)
                return Response(buf.getvalue(), media_type="image/jpeg")
            im.save(buf, format="PNG", compress_level=1)
        return Response(buf.getvalue(), media_type="image/png")

    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="static")
    return app


class TokenStore:
    """Opaque image tokens -> (path, window). Opaque so a file name never says which side a frame came from."""

    def __init__(self, cache_dir: Path):
        self.file = cache_dir / "image_tokens.json"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.map: dict[str, dict] = json.loads(self.file.read_text()) if self.file.exists() else {}

    def register(self, path: Path, window) -> str:
        tok = hashlib.sha1(f"{path}|{window}".encode()).hexdigest()[:20]
        if tok not in self.map:
            self.map[tok] = {"path": str(path), "window": list(window) if window else None}
            self.file.write_text(json.dumps(self.map))
        return tok

    def get(self, tok: str) -> dict | None:
        return self.map.get(tok)


def factory() -> FastAPI:
    return create_app()
