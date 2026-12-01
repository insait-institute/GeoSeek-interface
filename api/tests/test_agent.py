"""The agent API against the real backend app, in process, with a fake image provider (no network).

Run from the repo root: PYTHONPATH=backend:api .venv/bin/pytest api/tests -q
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import math
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geoseek_agent import Episode, InProcessBackend, anthropic_tools, openai_tools
from geoseek_agent.frame import Frame
from geoseek_agent.guidance import GUIDE, MODALITIES, SENSORS, system_prompt
from PIL import Image
from pyproj import Geod, Transformer

import geoseek_ui.app as backend_app
from geoseek_ui.config import load_config
from geoseek_ui.providers import FetchResult, NoData

ROOT = Path(__file__).resolve().parents[2]


class FakeProvider:
    """Pictures in UTM exactly covering the requested square; strip sensors have scenes on even days only."""

    name = "fake"

    def __init__(self, tmp: Path):
        self.tmp, self.calls = tmp, []

    def list_days(self, record, side, period_idx, modality):
        return []

    def availability(self, modality, lat, lon, radius_m, t0, t1):
        d, out = dt.date.fromisoformat(t0), {}
        while d.isoformat() <= t1:
            if modality in ("modis", "viirs") or d.toordinal() % 2 == 0:
                out[d.isoformat()] = {"n_scenes": 1, "cloud": 10.0}
            d += dt.timedelta(days=1)
        return out

    def fetch(self, req):
        self.calls.append(req)
        if req.time.endswith("-13"):
            return NoData("NoDataAvailable: nothing that day")
        zone = int((req.lon + 180) // 6) + 1
        crs = f"EPSG:{32600 + zone if req.lat >= 0 else 32700 + zone}"
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(req.lon, req.lat)
        r, n = req.radius_m, 400
        im = Image.new("RGB", (n, n), (200, 30, 30))
        p = self.tmp / f"{req.modality}_{req.lat:.5f}_{req.lon:.5f}_{req.radius_m:.0f}_{req.time}.png"
        im.save(p)
        grid = {"crs": crs, "transform": [2 * r / n, 0, x - r, 0, -2 * r / n, y + r], "width": n, "height": n}
        return FetchResult(path=p, grid=grid, modality=req.modality, day=req.time, gsd_m=2 * req.radius_m / n)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    cfg = load_config(ROOT / "config.example.toml")
    cfg.splits = [ROOT / "data" / "test.jsonl.gz"]
    cfg.log_dir, cfg.votes_dir, cfg.cache_dir = (tmp_path_factory.mktemp(x) for x in ("logs", "votes", "cache"))
    fake = FakeProvider(tmp_path_factory.mktemp("img"))
    orig = backend_app.make_provider
    backend_app.make_provider = lambda c, ds: fake
    try:
        client = TestClient(backend_app.create_app(cfg))
    finally:
        backend_app.make_provider = orig
    return {"client": client, "cfg": cfg, "fake": fake, "backend": InProcessBackend(client)}


def case_ids(env, n=3):
    return [json.loads(line)["event_id"] for line in gzip.open(ROOT / "data" / "test.jsonl.gz", "rt")][:n]


def opened(env, i=0, budget=5, name="model-x"):
    ep = Episode(env["backend"], case_ids(env)[i], name, budget)
    ep.start()
    return ep


def even_day(ep, near=0):
    d = near
    while dt.date.fromisoformat(ep.frame.date(d)).toordinal() % 2:
        d -= 1
    return d


def test_brief_is_the_ui_brief_and_blind(env):
    ep = opened(env)
    raw = env["client"].get(f"/api/pair/{ep.code}", params={"session_id": ep.sid}).json()
    assert [o["slug"] for o in raw["cause_options"]] == ep.options and ep.options[-1] == "cannot_tell"
    rec = next(json.loads(line) for line in gzip.open(ROOT / "data" / "test.jsonl.gz", "rt") if ep.case in line)
    text = ep.system_prompt() + ep.brief_text()
    for leak in (ep.frame.day0, f"{ep.frame.lat0:.2f}", f"{ep.frame.lon0:.2f}", rec["title"], rec["cause_class"]):
        assert leak not in text or leak in ep.options  # the true cause is one of the options, never singled out
    assert ep.brief["effect"]["description_no_context"] in text
    assert "reveal" not in raw and "title" not in json.dumps(raw)


def test_fetch_rules_match_the_ui(env):
    ep = opened(env, budget=3)
    fake = env["fake"]
    d = even_day(ep)
    n0 = len(fake.calls)
    r = ep.fetch_image("highres_photo", 0, 0, 20, 20, d)
    assert r.images and "picture p1" in r.text and len(fake.calls) == n0 + 1
    r = ep.fetch_image("highres_photo", 0, 0, 20, 20, d)  # same sensor, area, day: not asked again
    assert "already received as picture p1" in r.text and len(fake.calls) == n0 + 1 and ep.n_pictures == 1
    r = ep.fetch_image("highres_photo", 0, 0, 20, 20, d - 1)  # odd day: the catalogue has no scene
    assert "no scene" in r.text and len(fake.calls) == n0 + 1
    r = ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, -9000)  # before the sensor existed
    assert "no scene" in r.text and len(fake.calls) == n0 + 1
    r = ep.fetch_image("lowres_daily_a", 0, 0, 5000, 5000, d)
    assert "too large" in r.text
    # an empty result costs nothing and is not asked again
    while not ep.frame.date(d).endswith("-13"):
        d -= 1
    r = ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, d)
    assert "nothing came back" in r.text and ep.n_pictures == 1
    r = ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, d)
    assert "already came back empty" in r.text
    # the budget
    ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, d + 1)
    ep.fetch_image("lowres_daily_a", 0, 0, 30, 30, d + 1)
    assert ep.n_pictures == 3
    assert "answer now" in ep.fetch_image("lowres_daily_a", 0, 0, 40, 40, d + 1).text


def test_rectangle_is_cut_from_the_enclosing_square(env):
    ep = opened(env)
    r = ep.fetch_image("lowres_daily_a", 10, -5, 40, 10, 0)
    w, h = Image.open(io.BytesIO(r.images[0])).size
    assert abs(w / h - 4) < 0.1
    req = env["fake"].calls[-1]
    assert abs(req.radius_m - 20_000) < 1e-6  # the square around the rectangle was fetched


def test_same_picture_as_the_ui_request(env):
    ep = opened(env)
    r = ep.fetch_image("lowres_daily_b", 3, 4, 12, 12, 0)
    lat, lon = ep.frame.to_latlon(3, 4)
    c = env["client"]
    sid = c.post("/api/session").json()["session_id"]
    c.post(f"/api/session/{sid}/name", json={"name": "human"})
    c.get(f"/api/pair/{ep.code}", params={"session_id": sid})
    ui = c.post(
        f"/api/pair/{ep.code}/request",
        json={
            "session_id": sid,
            "modality": "viirs",  # the backend's name
            "lat": lat,
            "lon": lon,
            "radius_m": 6000,
            "time": ep.frame.date(0),
        },
    ).json()
    assert c.get(ui["image_url"]).content == r.images[0]


def test_view_map_and_answer_on_a_map_pixel(env):
    ep = opened(env, i=1, name="model-y")
    ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, 0)
    ep.fetch_image("lowres_daily_b", 30, 0, 20, 20, 0)
    r = ep.view_map(15, 0, 60, 30, 0)
    im = Image.open(io.BytesIO(r.images[0])).convert("RGB")
    assert im.size == (1000, 500) and "p1, p2" in r.text
    assert im.getpixel((150, 250)) == (200, 30, 30)  # a picture drawn where it belongs
    assert im.getpixel((250, 250))[2] == 255 and im.getpixel((950, 50)) == (0xE4, 0xE4, 0xE7)  # start dot; blank canvas
    assert ep.view_map(500, 500, 10, 10, 0).text.endswith("no picture of that day lies in this area")
    assert ep.call("view_map", {"east_km": 0, "north_km": 0, "width_km": 0, "height_km": 10, "day": 0}).text == (
        "bad arguments for view_map: width_km and height_km must be positive"
    )
    tiny = {"modality": "lowres_daily_a", "east_km": 0, "north_km": 0, "width_km": 0.0005, "height_km": 0.0005, "day": 0}
    r = ep.call("fetch_image", tiny)  # under 1 m the backend refuses it (400): told to the model, the case goes on
    assert r.text.startswith("bad arguments for fetch_image: ") and "out of range" in r.text and not r.done
    cause = ep.options[0]
    assert ep.answer(cause, -2, 1, {"image": "m1", "x": 500, "y": 250}, 7).done
    vote = json.loads((env["cfg"].votes_dir / "model_y.jsonl").read_text().splitlines()[-1])
    e, n = ep.frame.to_km(vote["answer"]["pin"]["lat"], vote["answer"]["pin"]["lon"])
    assert abs(e - 15) < 0.2 and abs(n) < 0.2
    assert vote["answer"]["day_from"] == ep.frame.date(-2) and vote["answer"]["day_to"] == ep.frame.date(1)
    assert vote["counted_in_benchmark"] and vote["score"]["n_requests"] == 2 and ep.score is not None


def test_answer_on_a_picture_pixel_and_cannot_tell(env):
    ep = opened(env, i=2, name="model-z")
    ep.fetch_image("lowres_daily_a", 0, 0, 20, 20, 0)
    assert "required" in ep.answer(ep.options[0], 0).text
    ep.answer(ep.options[0], 0, None, {"image": "p1", "x": 0, "y": 0})
    vote = json.loads((env["cfg"].votes_dir / "model_z.jsonl").read_text().splitlines()[-1])
    tl = ep.pictures[0].corners[0]
    assert abs(vote["answer"]["pin"]["lon"] - tl[0]) < 1e-9 and abs(vote["answer"]["pin"]["lat"] - tl[1]) < 1e-9
    ep2 = opened(env, i=0, name="model-z")
    assert ep2.answer("cannot_tell", 0).done


def test_frame_is_true_distance():
    f = Frame(70.0, 20.0, "2020-01-01")
    lat, lon = f.to_latlon(300.0, -200.0)
    e, n = f.to_km(lat, lon)
    assert abs(e - 300) < 1e-6 and abs(n + 200) < 1e-6
    d = Geod(ellps="WGS84").inv(20.0, 70.0, lon, lat)[2] / 1000
    assert abs(d - math.hypot(300, 200)) < 0.01
    assert f.date(-3) == "2019-12-29" and f.offset("2020-01-31") == 30


def test_guidance_and_tools():
    assert set(SENSORS) == set(MODALITIES) and all(len(s) >= 9 for s in SENSORS.values())
    assert GUIDE.startswith("General") and "Drifting iceberg" in GUIDE
    names = [t["function"]["name"] for t in openai_tools()]
    assert names == ["list_days", "fetch_image", "view_map", "answer"] == [t["name"] for t in anthropic_tools()]


MISSION_OR_YEAR = re.compile(r"modis|viirs|sentinel|landsat|orbit|did not exist|starts on|before day|"
                             r"\b(19[89]\d|20[0-4]\d)\b", re.IGNORECASE)


def test_no_mission_names_or_years_in_the_standing_text():
    text = system_prompt(50) + json.dumps(openai_tools()) + json.dumps(SENSORS)
    assert not MISSION_OR_YEAR.search(text), MISSION_OR_YEAR.search(text)
    assert all(m in text for m in MODALITIES)


def test_no_sensor_start_days(env):
    ep = opened(env, name="nodate")
    assert not MISSION_OR_YEAR.search(ep.brief_text()), MISSION_OR_YEAR.search(ep.brief_text())
    early = ep.list_days(["lowres_daily_a", "radar"], 0, 0, 20, 20, -9010, -9000).text  # before every sensor
    assert not MISSION_OR_YEAR.search(early)
    r = ep.fetch_image("radar", 0, 0, 20, 20, -9000).text  # before the sensor's first day: reads as no scene
    assert "no scene" in r and not MISSION_OR_YEAR.search(r)
    assert "unknown sensor" in ep.fetch_image("modis", 0, 0, 20, 20, 0).text  # the backend's names are not accepted
    assert "unknown sensor" in ep.list_days(["sentinel1_sar"], 0, 0, 20, 20, -1, 0).text


def test_list_days(env):
    ep = opened(env)
    t = ep.list_days(["radar", "lowres_daily_a"], 0, 0, 20, 20, -10, 0).text
    assert "radar:" in t and "lowres_daily_a: every day from day -10 to day 0" in t


SCRIPT = [
    ("list_days", {"modalities": ["lowres_daily_a"], "east_km": 0, "north_km": 0, "width_km": 20, "height_km": 20,
                   "from_day": -3, "to_day": 0}),
    ("fetch_image", {"modality": "lowres_daily_a", "east_km": 0, "north_km": 0, "width_km": 20, "height_km": 20,
                     "day": 0}),
    ("view_map", {"east_km": 0, "north_km": 0, "width_km": 40, "height_km": 40, "day": 0}),
    ("answer", {"cause_class": "cannot_tell", "day_from": 0}),
]


def test_the_driver_plays_a_case_with_native_tool_calls(env):
    from geoseek_agent.run import NO_CALL, play

    seen = []

    def chat(messages):
        seen.append(messages[-1])
        if len(seen) == 1:  # a reply without a tool call is answered with the reminder
            return {"choices": [{"message": {"content": "thinking"}}]}
        name, args = SCRIPT[len(seen) - 2]
        call = {"id": f"c{len(seen)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}

    ep = Episode(env["backend"], case_ids(env)[1], "driver-native", 5)
    assert play(chat, ep) == "answered" and ep.score is not None and ep.n_pictures == 1
    assert seen[1]["content"] == NO_CALL
    assert seen[3]["role"] == "user" and seen[3]["content"][1]["type"] == "image_url"  # the picture went back


def test_the_driver_plays_a_case_in_the_text_format_and_asks_for_the_answer_once(env):
    from geoseek_agent.run import ANSWER_NOW, play

    seen = []

    def chat(messages):
        seen.append(messages[-1])
        return {"choices": [{"message": {"content": "<tool_call>" + json.dumps(
            {"name": "fetch_image", "arguments": {**SCRIPT[1][1], "day": -2 * len(seen)}}) + "</tool_call>"}}]}

    ep = Episode(env["backend"], case_ids(env)[1], "driver-text", 2)
    assert play(chat, ep, text_tools=True) == "no_answer" and ep.n_pictures == 2
    assert seen[2]["content"] == ANSWER_NOW and len(seen) == 3  # asked once after the budget, then closed
    vote = json.loads((env["cfg"].votes_dir / "driver_text.jsonl").read_text().splitlines()[-1])
    assert vote["answer"]["cause_class"] is None


def test_no_answer_is_told_apart_from_cannot_tell(env):
    ep = opened(env, i=2, name="silent")
    ep.no_answer()
    vote = json.loads((env["cfg"].votes_dir / "silent.jsonl").read_text().splitlines()[-1])
    assert vote["answer"]["cause_class"] is None and vote["answer"]["pin"] is None and vote["counted_in_benchmark"]
