"""Blind is enforced on the server: 50 random pairs, no hidden field in any response body before reveal."""

import datetime as dt
import json
import random

import pytest

from geoseek_ui.data import HIDDEN_SIDE, HIDDEN_TOP, start_of

N = 50


def hidden_strings(r: dict) -> list[str]:
    """Values a player must not see: hidden text, and the cause's coordinates."""
    vals = [
        r["title"],
        r["source_url"],
        r["cause"]["description"],
        r["effect"]["description"],
        r["cause"]["description_no_context"],
    ]
    for side in ("cause", "effect"):
        for k in ("anchor_place", "anchor_context", "geocode_matched_name"):
            if r[side].get(k):
                vals.append(str(r[side][k]))
    for p in r["cause"]["track"]:
        vals.append(json.dumps(p.get("geometry") or p.get("bbox"))[:60])
    return [v for v in vals if isinstance(v, str) and len(v) >= 8]


def walk_keys(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            out.add(k)
            walk_keys(v, out)
    elif isinstance(o, list):
        for v in o:
            walk_keys(v, out)


def test_fifty_random_pairs_are_blind(client, ds, session_id):
    rng = random.Random(7)
    ids = rng.sample(ds.order, N)
    for eid in ids:
        r = ds.get(eid)
        bodies = []
        b = client.get(f"/api/pair/{eid}", params={"session_id": session_id})
        assert b.status_code == 200
        bodies.append(b.text)
        p = r["effect"]["track"][0]
        q = client.post(
            f"/api/pair/{eid}/request",
            json={
                "session_id": session_id,
                "modality": "modis",
                "lat": p["lat"],
                "lon": p["lon"],
                "radius_m": 20000,
                "time": r["effect"]["time_start"],
            },
        )
        assert q.status_code == 200
        bodies.append(q.text)
        lst = client.get("/api/records", params={"session_id": session_id, "effect_class": r["effect_class"]})
        bodies.append(lst.text)
        bodies.append(client.get(f"/api/session/{session_id}").text)
        keys: set = set()
        for t in bodies:
            walk_keys(json.loads(t), keys)
        for k in (
            HIDDEN_TOP
            + HIDDEN_SIDE
            + (
                "file",
                "served",
                "reveal",
                "cause_class_raw",
                "source_block",
                "footprint",
                "bounds",
                "bbox",
                "geometry",
                # the effect is one point on one day: its window and its other observations come with the reveal
                "time_end",
                "in_window",
                "window",
                "n_periods",
            )
        ):
            assert k not in keys, (eid, k)
        if r.get("_source"):
            assert r["_source"] not in keys, (eid, r["_source"])
        for s in hidden_strings(r):
            for t in bodies:
                assert s not in t, (eid, s[:40])
        body = json.loads(bodies[0])
        slugs = {o["slug"] for o in body["cause_options"]}
        assert "cannot_tell" in slugs and len(slugs) >= 2
        assert set(body["effect"]) == {"description_no_context", "day", "anchor", "days"}, eid
        st = start_of(r)  # the start-points file's day and point, not the record's own first observation
        assert body["effect"]["anchor"] == {"lat": st["lat"], "lon": st["lon"]} and body["effect"]["day"] == st["day"]
        for mod in body["effect"]["days"]:
            assert mod in {"modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"}
        client.post(f"/api/pair/{eid}/skip", json={"session_id": session_id})


def test_every_case_starts_at_its_start_point(client, ds, session_id):
    """Every case loaded has a line in the start-points file (the models' start), and the brief and the list give
    exactly that day and point; the attempt's open is logged with it."""
    cfg = client.app.state.cfg
    if not cfg.start_points:
        pytest.skip("no start_points in the config")
    lines = {json.loads(ln)["event_id"]: json.loads(ln) for ln in open(cfg.start_points)}
    assert all(eid in lines for eid in ds.order)
    for eid in random.Random(11).sample(ds.order, 20):
        st, u = start_of(ds.get(eid)), lines[eid]
        assert (st["lat"], st["lon"], st["day"]) == (u["start_lat"], u["start_lon"], u["start_day"])
        b = client.get(f"/api/pair/{eid}", params={"session_id": session_id}).json()
        assert b["effect"]["day"] == st["day"] and b["effect"]["anchor"] == {"lat": st["lat"], "lon": st["lon"]}
        lo, hi = b["scrubber"]["from"], b["scrubber"]["to"]
        assert lo < st["day"] < hi
        client.post(f"/api/pair/{eid}/skip", json={"session_id": session_id})


def test_brief_days_come_from_the_catalogue_not_the_record(client, ds, session_id, monkeypatch):
    """The brief's days with scenes are the catalogue's over the scrubber window around the start point, the same for
    every cause: the record's own effect listing (cut per cause type) must not reach the player."""
    cfg, provider = client.app.state.cfg, client.app.state.provider
    calls = []

    def fake(modality, lat, lon, radius_m, t0, t1):
        calls.append((modality, lat, lon, radius_m, t0, t1))
        return {t0: {"n_scenes": 1, "cloud": 12.0}, t1: {"n_scenes": 0, "cloud": None}}

    monkeypatch.setattr(provider, "availability", fake)
    for eid in random.Random(5).sample(ds.order, 10):
        st = start_of(ds.get(eid))
        calls.clear()
        days = client.get(f"/api/pair/{eid}", params={"session_id": session_id}).json()["effect"]["days"]
        d0 = dt.date.fromisoformat(st["day"])
        t0 = (d0 - dt.timedelta(days=cfg.scrubber_pad_days[0])).isoformat()
        t1 = (d0 + dt.timedelta(days=cfg.scrubber_pad_days[1])).isoformat()
        assert set(days) == {"sentinel2_rgb", "sentinel1_sar", "landsat_rgb"}, eid
        for m, per in days.items():
            assert set(per) == {t0, t1}, (eid, m)
            assert per[t0]["fetchable"] and not per[t1]["fetchable"]
        assert {c[1:] for c in calls} == {(st["lat"], st["lon"], cfg.brief_listing_radius_km * 1000.0, t0, t1)}
