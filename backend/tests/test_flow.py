"""Open a pair, request, answer, reveal: the score and the log schema."""

import json

from geoseek_ui.data import code_of

EID = "hms_2018036596_2"
CODE = code_of(EID)


def test_request_answer_reveal_and_log(client, cfg, session_id):
    b = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert b["effect"]["description_no_context"] and "title" not in b
    q = client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "sentinel2_rgb",
            "lat": 39.81,
            "lon": -111.66,
            "radius_m": 10000,
            "time": "2018-09-10",
        },
    ).json()
    assert q["status"] == "ok", q
    assert q["day"] == "2018-09-10" and q["grid"]["crs"] == "EPSG:32612"
    assert len(q["corners"]) == 4 and q["gsd_m"] == 10.0
    img = client.get(q["image_url"])
    assert img.status_code == 200 and img.headers["content-type"].startswith("image/")
    nd = client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "landsat_rgb",
            "lat": 39.81,
            "lon": -111.66,
            "radius_m": 10000,
            "time": "2018-01-01",
        },
    ).json()
    assert nd["status"] == "no_data" and nd["counted"] is False and nd["n_requests"] == 1  # logged, not counted
    client.post(
        f"/api/pair/{EID}/answer",
        json={
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 39.81, "lon": -111.66},
            "day": "2018-09-11",
        },
    )
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    sc = rv["score"]
    assert {k: sc[k] for k in ("class_correct", "pin_km", "day_error_days", "n_requests", "answered")} == {
        "class_correct": True,
        "pin_km": 0.0,
        "day_error_days": 0,
        "n_requests": 1,
        "answered": True,  # one picture
    }
    assert sc["window_days"] == 1 and sc["window_excess_days"] == 0 and sc["cause_window_days"] >= 1
    # the cost beyond the count: area asked and pixels served, over the requests that returned a picture
    assert q["area_km2"] == 400.0 and q["pixels"] == q["grid"]["width"] * q["grid"]["height"]
    assert sc["area_km2"] == 400.0 and sc["pixels"] == q["pixels"]
    assert rv["solved"] is True and rv["personal_best"] is True
    assert rv["reveal"]["title"] and rv["reveal"]["cause"]["description"] and rv["reveal"]["human_verification"]
    assert rv["reveal"]["effect"]["track"][0]["footprint"] and rv["reveal"]["cause"]["track"][0]["footprint"]
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    assert [ln["action"] for ln in lines] == [
        "set_name",
        "open_pair",
        "request_image",
        "request_image",
        "answer",
        "reveal",
    ]
    for ln in lines:
        assert set(ln) == {"t", "event_id", "action", "args", "result"}
    req = lines[2]  # set_name, open_pair, then the first request
    assert list(req["args"]) == ["modality", "lat", "lon", "radius_m", "time"]
    assert "fetch_wait_s" in req["result"] and "wall_clock_s" in lines[-1]["result"]["timing"]
    st = client.get(f"/api/session/{session_id}").json()
    assert st["played"][CODE]["action"] == "reveal"
    ps = client.get("/api/stats").json()["pairs"][EID]
    assert (
        ps["tries"] >= 1 and ps["ever_solved"] and ps["min_requests"] == 1 and ps["guessed"] == 0 and ps["partly"] == 0
    )
    assert ps["avg_requests_solved"] is not None and ps["avg_requests_per_try"] is not None
    # after the verdict the attempt is closed: no more requests or answers until a retry opens a new attempt
    closed = client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    # after the verdict the case is locked for solving, but a picture may still be fetched to review it: allowed,
    # flagged as review, not counted
    assert closed.status_code == 200 and closed.json()["review"] is True and closed.json()["counted"] is False
    assert (
        client.post(f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "x"}).status_code == 409
    )
    # after the verdict the pair re-opens revealed
    again = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert "reveal" in again
    exp = client.get(f"/api/session/{session_id}/export")
    n_now = len((cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines())
    # + the review fetch above: the export is the whole log
    assert exp.status_code == 200 and exp.text.count("\n") == n_now == len(lines) + 1


def test_pin_distance_and_day_error(client, ds):
    from geoseek_ui.scoring import score

    r = ds.get(EID)
    s = score(
        r,
        "wildfire_agricultural_burning",
        {"cause_class": "volcanic_eruption", "pin": {"lat": 41.0, "lon": -111.66}, "day": "2018-09-20"},
        4,
    )
    assert s["class_correct"] is False and 100 < s["pin_km"] < 120 and s["day_error_days"] == 7


def test_resolution_matches_model_cap(client):
    r = client.get("/api/resolution", params={"modality": "sentinel2_rgb", "radius_m": 10000}).json()
    assert r["gsd_m"] == 20.0 and r["px"] == 1000
    r = client.get("/api/resolution", params={"modality": "sentinel2_rgb", "radius_m": 2000}).json()
    assert r["gsd_m"] == 10.0


def test_acceptance_records(client, ds):
    rows = client.get("/api/records").json()["rows"]
    assert len(rows) == len(ds.records)  # every case, whatever we rate it; the rating itself is never sent
    assert not any("data_type" in r or "split" in r for r in rows)
    agreed = client.get("/api/records", params={"data_type": "agreed"}).json()["rows"]  # the filter still works for us
    assert len(agreed) == sum(1 for r in ds.records.values() if r.get("data_type") == "agreed") > 0
    assert len(rows) == len({r["code"] for r in rows})  # no duplicates
    rh = ds.get("discharge_cmems_21603100016_20191221")["effect"]["track"][0]
    assert abs(rh["lat"] - 43.31) < 0.1 and abs(rh["lon"] - 4.90) < 0.1  # the Rhone mouth
    a68 = ds.get("nic_a68")["effect"]["track"][0]
    assert -69 < a68["lat"] < -66 and -63 < a68["lon"] < -58  # Larsen C


def test_requests_survive_switching_pairs(client, session_id):
    a, b = "hms_2018036596_2", "nic_a68"
    client.get(f"/api/pair/{a}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{a}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.get(f"/api/pair/{b}", params={"session_id": session_id})
    again = client.get(f"/api/pair/{a}", params={"session_id": session_id}).json()
    assert len(again["requests"]) == 1
    client.post(
        f"/api/pair/{a}/request",
        json={
            "session_id": session_id,
            "modality": "viirs",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    rv = client.post(f"/api/pair/{a}/reveal", json={"session_id": session_id}).json()
    assert rv["score"]["n_requests"] == 2
    st = client.get(f"/api/session/{session_id}").json()
    assert code_of(a) in st["played"] and code_of(b) in st["pending"]


def test_export_import_roundtrip(client, cfg, session_id):
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "wildfire_agricultural_burning"}
    )
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    text = client.get(f"/api/session/{session_id}/export").text
    imp = client.post("/api/session/import", content=text.encode()).json()
    assert imp["session_id"] != session_id and imp["lines"] == text.count("\n")
    assert imp["state"]["played"][CODE]["score"]["class_correct"] is True
    bad = client.post("/api/session/import", content=b"hello\n")
    assert bad.status_code == 400
    # importing a log does not count its reveals again; playing on from the imported session does
    before = client.get("/api/stats").json()["pairs"][EID]["tries"]
    client.post("/api/session/import", content=text.encode())
    assert client.get("/api/stats").json()["pairs"][EID]["tries"] == before
    sid2 = imp["session_id"]
    client.get("/api/pair/nic_a68", params={"session_id": sid2})
    client.post("/api/pair/nic_a68/reveal", json={"session_id": sid2})
    text2 = client.get(f"/api/session/{sid2}/export").text
    l2 = text2.splitlines()
    assert json.loads(l2[0])["action"] == "import" and l2[1] == text.splitlines()[0]  # marker, then the old lines
    assert len(l2) == text.count("\n") + 3  # marker + old + 2 new appended (open, reveal)
    # the marker is what tells a rebuild which verdicts are copies (never re-counted), whatever the file order
    from geoseek_ui.stats import Benchmark

    rb = Benchmark(cfg.log_dir / "rebuilt-after-import.json")
    rb.rebuild_from_logs(cfg.log_dir)
    assert rb.view(EID)["tries"] == client.get("/api/stats").json()["pairs"][EID]["tries"]
    # the personal best still points at the ORIGINAL session, not at the imported copy of the same verdict
    from geoseek_ui.stats import BestBook

    bb = BestBook(cfg.log_dir / "rebuilt-after-import-best.json")
    bb.rebuild_from_logs(cfg.log_dir)
    assert json.loads((cfg.log_dir / "rebuilt-after-import-best.json").read_text()) == json.loads(
        (cfg.log_dir / "best.json").read_text()
    )


def test_retry_is_personal_only(client, session_id):
    def tries():
        return client.get("/api/stats").json()["pairs"].get(EID, {}).get("tries", 0)

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "volcanic_eruption"})
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    assert rv["counted"] is True and rv["attempt"] == 1 and rv["score"]["class_correct"] is False
    t1 = tries()
    # opening again shows the verdict, not a new attempt
    b = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert "reveal" in b and b["attempts_done"] == 1
    # retry: a fresh attempt, requests allowed again, not counted globally
    b = client.get(f"/api/pair/{EID}", params={"session_id": session_id, "retry": 1}).json()
    assert "reveal" not in b and b["attempt"] == 2 and b["requests"] == []
    assert (
        client.post(
            f"/api/pair/{EID}/request",
            json={
                "session_id": session_id,
                "modality": "modis",
                "lat": 40.5,
                "lon": -111.0,
                "radius_m": 50000,
                "time": "2018-09-13",
            },
        ).status_code
        == 200
    )
    client.post(
        f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "wildfire_agricultural_burning"}
    )
    rv2 = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    assert rv2["counted"] is False and rv2["attempt"] == 2 and rv2["score"]["class_correct"] is True
    assert tries() == t1
    hist = client.get(f"/api/session/{session_id}/attempts").json()["attempts"]
    mine = [h for h in hist if h["code"] == CODE]
    assert (
        [h["attempt"] for h in mine] == [2, 1]
        and mine[0]["class_correct"] is True
        and mine[1]["class_correct"] is False
    )
    st = client.get(f"/api/session/{session_id}").json()
    assert st["played"][CODE]["attempts"] == 2 and st["played"][CODE]["ever_solved"] is False  # class right only


def test_benchmark_rebuilt_from_logs_matches_live(client, cfg):
    """The session logs are the source of truth: a benchmark rebuilt from them must equal the live file,
    which means the rebuild must also skip retries."""
    import json

    from geoseek_ui.stats import Benchmark

    live = json.loads((cfg.log_dir / "benchmark.json").read_text())
    assert live["pairs"], "earlier tests should have left verdicts behind"
    rebuilt = Benchmark(cfg.log_dir / "rebuilt-benchmark.json")
    rebuilt.rebuild_from_logs(cfg.log_dir)
    assert json.loads((cfg.log_dir / "rebuilt-benchmark.json").read_text())["pairs"] == live["pairs"]
    assert client.get("/api/stats").json()["pairs"].keys() == live["pairs"].keys()


def test_name_votes_and_resume_by_name(client, cfg, session_id):
    import json

    assert client.post(f"/api/session/{session_id}/name", json={"name": "  "}).status_code == 400
    assert client.post(f"/api/session/{session_id}/name", json={"name": "Alex P"}).json()["name"] == "Alex P"
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer",
        json={
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 39.81, "lon": -111.66},
            "day": "2018-09-11",
        },
    )
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    votes = (cfg.votes_dir / "alex_p.jsonl").read_text().splitlines()
    v = json.loads(votes[-1])
    assert (
        v["reviewer"] == "Alex P" and v["event_id"] == EID and v["attempt"] == 1 and v["counted_in_benchmark"] is True
    )
    assert v["answer"]["cause_class"] == "wildfire_agricultural_burning" and v["score"]["class_correct"] is True
    # resume on "another browser": the latest session with that name
    found = client.get("/api/sessions/by-name", params={"name": "alex p"}).json()
    assert found["session_id"] == session_id and found["name"] == "Alex P" and CODE in found["played"]
    assert client.get("/api/sessions/by-name", params={"name": "nobody"}).status_code == 404
    # a retry vote is written too, flagged as not counted
    client.get(f"/api/pair/{EID}", params={"session_id": session_id, "retry": 1})
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    v2 = json.loads((cfg.votes_dir / "alex_p.jsonl").read_text().splitlines()[-1])
    assert v2["attempt"] == 2 and v2["counted_in_benchmark"] is False


def test_every_action_is_logged(client, cfg, session_id):
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    for action, args in [
        ("set_view", {"lat": 40.5, "lon": -111.0, "zoom": 8.2, "bounds": [-112, 40, -110, 41]}),
        ("select_modality", {"modality": "modis", "selected": False}),
        ("set_square", {"lat": 40.51, "lon": -111.02, "radius_m": 8000}),
        ("place_pin", {"lat": 39.8, "lon": -111.6}),
        ("set_time", {"time": "2018-09-12"}),
        ("toggle_layer", {"modality": "viirs", "visible": False}),
    ]:
        assert (
            client.post(
                f"/api/session/{session_id}/log", json={"event_id": EID, "action": action, "args": args}
            ).status_code
            == 200
        )
    assert (
        client.post(
            f"/api/session/{session_id}/log", json={"event_id": EID, "action": "reveal", "args": {}}
        ).status_code
        == 400
    )
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    actions = [ln["action"] for ln in lines]
    for a in ("open_pair", "set_view", "select_modality", "set_square", "place_pin", "set_time", "toggle_layer"):
        assert a in actions
    assert all(set(ln) == {"t", "event_id", "action", "args", "result"} for ln in lines)


def test_case_code_hides_the_id(client, session_id):
    code = client.get(f"/api/code/{EID}").json()["code"]
    assert code == CODE and code.startswith("c") and EID not in code
    b = client.get(f"/api/pair/{code}", params={"session_id": session_id})  # the code works as the path key
    assert b.status_code == 200 and b.json()["code"] == code and "event_id" not in b.json()
    rows = client.get("/api/records").json()["rows"]
    assert all("event_id" not in r and r["code"].startswith("c") for r in rows)
    assert EID not in client.get("/api/records").text
    rnd = client.get("/api/records/random", params={"session_id": session_id}).json()
    assert "code" in rnd and "event_id" not in rnd


def test_attempt_ranking_order():
    """Right cause first; then a full answer (date and pin given) beats a partial one; then how many of
    date/place are exact; then closeness with date and place weighted equally (a week == 10 km);
    then fewest requests."""
    from geoseek_ui.session import attempt_rank

    def a(right, day, pin, n):
        return {"score": {"class_correct": right, "day_error_days": day, "pin_km": pin, "n_requests": n}}

    right_fewer = a(True, 0, 0.0, 3)
    right_both = a(True, 0, 0.0, 9)
    right_date_only = a(True, 0, 3.0, 9)  # one component off: 3 km
    right_place_only = a(True, 2, 0.0, 1)  # one component off: 2 days == 2.9 km -> ranks before 3 km
    right_both_off_near = a(True, 1, 1.0, 1)  # both off, but barely
    right_far = a(True, 10, 500.0, 1)
    no_pin = a(True, 0, None, 1)  # missing pin is worst place -> after everything with a pin
    wrong_perfect = a(False, 0, 0.0, 1)
    ranked = sorted(
        [
            right_far,
            right_date_only,
            right_place_only,
            right_both,
            right_fewer,
            wrong_perfect,
            no_pin,
            right_both_off_near,
        ],
        key=attempt_rank,
    )
    assert ranked == [
        right_fewer,
        right_both,
        right_place_only,
        right_date_only,
        right_both_off_near,
        right_far,
        no_pin,
        wrong_perfect,
    ]
    # symmetry: swapping the date and place errors (in rank units) gives the same rank
    assert attempt_rank(a(True, 7, 0.0, 5)) == attempt_rank(a(True, 0, 10.0, 5))
    # a window wider than the cause window counts as time error too: a 30-day-wide hit ranks below a 1-day hit
    wide = {
        "score": {"class_correct": True, "day_error_days": 0, "pin_km": 0.0, "n_requests": 1, "window_excess_days": 29}
    }
    assert attempt_rank(right_fewer) < attempt_rank(wide) and attempt_rank(wide) < attempt_rank(right_far)


def test_best_first_attempt_is_kept_globally(client, cfg):
    """The benchmark keeps the best FIRST attempt per case by the same rank, with the reviewer's name,
    and a rebuild from the logs yields the same record."""
    import json

    from geoseek_ui.stats import Benchmark

    def play(name, cause, day, lat, lon):
        sid = client.post("/api/session").json()["session_id"]
        client.post(f"/api/session/{sid}/name", json={"name": name})
        client.get(f"/api/pair/{EID}", params={"session_id": sid})
        client.post(
            f"/api/pair/{EID}/request",
            json={
                "session_id": sid,
                "modality": "modis",
                "lat": 40.5,
                "lon": -111.0,
                "radius_m": 50000,
                "time": day,
            },
        )
        client.post(
            f"/api/pair/{EID}/answer",
            json={"session_id": sid, "cause_class": cause, "pin": {"lat": lat, "lon": lon}, "day": day},
        )
        return client.post(f"/api/pair/{EID}/reveal", json={"session_id": sid}).json()

    before = client.get("/api/stats").json()["pairs"].get(EID, {}).get("best")
    r_wrong = play("Globe A", "volcanic_eruption", "2018-09-13", 40.5, -111.0)
    r_right = play("Globe B", "wildfire_agricultural_burning", "2018-09-13", 40.5, -111.0)
    assert r_wrong["counted"] and r_right["counted"]
    best = client.get("/api/stats").json()["pairs"][EID]["best"]
    assert best is not None and best["score"]["class_correct"] is True
    if before is None or before["score"]["class_correct"] is False:
        assert best["reviewer"] == "Globe B" and best["score"] == r_right["score"]
    # same record after a rebuild from the session logs
    rebuilt = Benchmark(cfg.log_dir / "rebuilt2-benchmark.json")
    rebuilt.rebuild_from_logs(cfg.log_dir)
    rb = json.loads((cfg.log_dir / "rebuilt2-benchmark.json").read_text())["pairs"][EID]["best"]
    assert rb["score"] == best["score"] and rb["reviewer"] == best["reviewer"]
    # the verdict response carries it too
    assert r_right["stats"]["best"]["score"] == best["score"]


def test_best_attempt_is_kept_per_question(client, session_id):
    import json

    client.post(f"/api/session/{session_id}/name", json={"name": "Best Keeper"})
    # attempt 1: wrong class, 1 request
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer",
        json={"session_id": session_id, "cause_class": "volcanic_eruption", "day": "2018-09-13"},
    )
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    # attempt 2: right class, date 5 days off, 1 request
    client.get(f"/api/pair/{EID}", params={"session_id": session_id, "retry": 1})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer",
        json={"session_id": session_id, "cause_class": "wildfire_agricultural_burning", "day": "2018-09-18"},
    )
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    # attempt 3: right class, date inside, pin inside, 3 requests -> the best despite more requests
    client.get(f"/api/pair/{EID}", params={"session_id": session_id, "retry": 1})
    for d in ("2018-09-11", "2018-09-12", "2018-09-13"):
        client.post(
            f"/api/pair/{EID}/request",
            json={
                "session_id": session_id,
                "modality": "modis",
                "lat": 40.5,
                "lon": -111.0,
                "radius_m": 50000,
                "time": d,
            },
        )
    client.post(
        f"/api/pair/{EID}/answer",
        json={
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 39.81, "lon": -111.66},
            "day": "2018-09-11",
        },
    )
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    st = client.get(f"/api/session/{session_id}").json()
    best = st["played"][CODE]["best"]
    assert best["attempt"] == 3 and best["score"]["day_error_days"] == 0 and best["score"]["pin_km"] == 0.0
    rows = [h for h in client.get(f"/api/session/{session_id}/attempts").json()["attempts"] if h["code"] == CODE]
    assert [(h["attempt"], h["best"]) for h in rows] == [(3, True), (2, False), (1, False)]
    # every attempt is in the vote file, all requests are in the log
    votes = [json.loads(line) for line in open(client.app.state.cfg.votes_dir / "best_keeper.jsonl")]
    assert [v["attempt"] for v in votes if v["event_id"] == EID] == [1, 2, 3]
    log = [json.loads(line) for line in open(client.app.state.cfg.log_dir / f"{session_id}.jsonl")]
    assert sum(1 for ln in log if ln["action"] == "request_image") == 5


def test_best_book_spans_sessions_by_name(client, cfg):
    import json

    def play(sid, day, pin):
        client.get(f"/api/pair/{EID}", params={"session_id": sid})
        client.post(
            f"/api/pair/{EID}/request",
            json={
                "session_id": sid,
                "modality": "modis",
                "lat": 40.5,
                "lon": -111.0,
                "radius_m": 50000,
                "time": "2018-09-13",
            },
        )
        client.post(
            f"/api/pair/{EID}/answer",
            json={"session_id": sid, "cause_class": "wildfire_agricultural_burning", "pin": pin, "day": day},
        )
        return client.post(f"/api/pair/{EID}/reveal", json={"session_id": sid}).json()

    s1 = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{s1}/name", json={"name": "Spanner"})
    r1 = play(s1, "2018-09-20", {"lat": 41.0, "lon": -111.66})  # right class, 7 days off, far pin
    assert r1["solved"] is False and r1["personal_best"] is True
    s2 = client.post("/api/session").json()["session_id"]  # another browser, same name
    client.post(f"/api/session/{s2}/name", json={"name": "Spanner"})
    r2 = play(s2, "2018-09-11", {"lat": 39.81, "lon": -111.66})  # all three right
    assert r2["solved"] is True and r2["personal_best"] is True
    best = client.get("/api/best", params={"name": "Spanner"}).json()["best"][CODE]
    assert best["session_id"] == s2 and best["solved"] is True and best["score"]["pin_km"] == 0.0
    on_disk = json.loads((cfg.log_dir / "best.json").read_text())["best"]["Spanner"][EID]
    assert on_disk["session_id"] == s2
    s3 = client.post("/api/session").json()["session_id"]  # a worse later attempt does not replace it
    client.post(f"/api/session/{s3}/name", json={"name": "Spanner"})
    r3 = play(s3, "2018-09-25", None)
    assert r3["personal_best"] is False
    assert client.get("/api/best", params={"name": "Spanner"}).json()["best"][CODE]["session_id"] == s2


def test_name_is_required_to_play(client):
    """No name, no play: opening, requesting, answering, revealing and skipping all refuse with 409."""
    sid = client.post("/api/session").json()["session_id"]
    assert client.get(f"/api/pair/{EID}", params={"session_id": sid}).status_code == 409
    req = {"session_id": sid, "modality": "modis", "lat": 40.5, "lon": -111.0, "radius_m": 50000, "time": "2018-09-13"}
    assert client.post(f"/api/pair/{EID}/request", json=req).status_code == 409
    assert client.post(f"/api/pair/{EID}/answer", json={"session_id": sid, "cause_class": "x"}).status_code == 409
    assert client.post(f"/api/pair/{EID}/reveal", json={"session_id": sid}).status_code == 409
    assert client.post(f"/api/pair/{EID}/skip", json={"session_id": sid}).status_code == 409
    client.post(f"/api/session/{sid}/name", json={"name": "Now Named"})
    assert client.get(f"/api/pair/{EID}", params={"session_id": sid}).status_code == 200


def test_name_set_later_claims_earlier_verdicts(client, cfg, session_id):
    """Legacy / imported logs can hold verdicts cast without a name. Typing a name on such a session re-files them
    under it (votes, personal best, global best-first) and a rebuild from the logs agrees."""
    import json

    from geoseek_ui.stats import Benchmark, BestBook

    # a named session plays one verdict; its exported log minus the set_name line looks like an old anonymous log
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 40.5,
            "lon": -111.0,
            "radius_m": 50000,
            "time": "2018-09-13",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer",
        json={
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 40.5, "lon": -111.0},
            "day": "2018-09-13",
        },
    )
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    log = client.get(f"/api/session/{session_id}/export").text
    anon_log = "\n".join(ln for ln in log.splitlines() if '"set_name"' not in ln) + "\n"
    sid = client.post("/api/session/import", content=anon_log).json()["session_id"]
    assert client.get(f"/api/session/{sid}").json()["name"] is None
    assert client.get("/api/best", params={"name": "Late Namer"}).json()["best"] == {}
    r = client.post(f"/api/session/{sid}/name", json={"name": "Late Namer"}).json()
    assert r["claimed"] == 1
    # votes: a line under the name, marked as claimed, pointing at the imported session
    rows = [json.loads(ln) for ln in (cfg.votes_dir / "late_namer.jsonl").read_text().splitlines()]
    mine = [v for v in rows if v["session_id"] == sid]
    assert len(mine) == 1 and mine[0]["claimed_later_from"] == "anonymous" and mine[0]["score"] == rv["score"]
    # personal best under the name, no anonymous entry left for that session
    assert client.get("/api/best", params={"name": "Late Namer"}).json()["best"][CODE]["session_id"] == sid
    assert f"anonymous:{sid}" not in json.loads((cfg.log_dir / "best.json").read_text())["best"]
    # naming again claims nothing more
    assert client.post(f"/api/session/{sid}/name", json={"name": "Late Namer"}).json()["claimed"] == 0
    # rebuild from logs == live
    rb = BestBook(cfg.log_dir / "rebuilt3-best.json")
    rb.rebuild_from_logs(cfg.log_dir)
    assert json.loads((cfg.log_dir / "rebuilt3-best.json").read_text())["best"]["Late Namer"][EID]["session_id"] == sid
    bm = Benchmark(cfg.log_dir / "rebuilt3-benchmark.json")
    bm.rebuild_from_logs(cfg.log_dir)
    rebuilt = json.loads((cfg.log_dir / "rebuilt3-benchmark.json").read_text())["pairs"]
    live = json.loads((cfg.log_dir / "benchmark.json").read_text())["pairs"]
    diff = {
        (e, k): (live.get(e, {}).get(k), rebuilt.get(e, {}).get(k))
        for e in set(live) | set(rebuilt)
        for k in set(live.get(e, {})) | set(rebuilt.get(e, {}))
        if live.get(e, {}).get(k) != rebuilt.get(e, {}).get(k)
    }
    assert not diff, f"live vs rebuilt: {diff}"


def test_time_window_answer_scoring(client, session_id):
    """The answer's time part is a window. Error = gap to the cause window (0 when they overlap) plus how many days
    wider than the cause window it is; a wide-open window is never "solved"."""
    import datetime as dt

    def play(day_from, day_to=None, retry=False):
        client.get(f"/api/pair/{EID}", params={"session_id": session_id, **({"retry": 1} if retry else {})})
        client.post(
            f"/api/pair/{EID}/request",
            json={
                "session_id": session_id,
                "modality": "modis",
                "lat": 39.81,
                "lon": -111.66,
                "radius_m": 10000,
                "time": "2018-09-11",
            },
        )
        body = {
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 39.81, "lon": -111.66},
        }
        body.update({"day_from": day_from, "day_to": day_to} if day_to else {"day": day_from})
        client.post(f"/api/pair/{EID}/answer", json=body)
        return client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()

    r = play("2018-09-11")  # a one-day window inside the cause window
    s0, e0 = r["reveal"]["cause"]["time_start"], r["reveal"]["cause"]["time_end"]
    cause_days = (dt.date.fromisoformat(e0) - dt.date.fromisoformat(s0)).days + 1
    assert r["score"]["day_error_days"] == 0 and r["score"]["window_excess_days"] == 0 and r["solved"] is True
    assert r["reveal"]["last_answer"]["day_from"] == "2018-09-11" if "last_answer" in r["reveal"] else True
    # a window around the truth: overlaps (gap 0), a few days wider -> still solved within the slack
    r = play("2018-09-08", "2018-09-16", retry=True)
    sc = r["score"]
    assert sc["day_error_days"] == 0 and sc["window_days"] == 9 and sc["window_excess_days"] == max(0, 9 - cause_days)
    assert r["solved"] is (sc["window_excess_days"] <= 7)
    # a wide-open window: overlaps, but far too wide -> not solved, and ranks below the tight answers
    r = play("2018-01-01", "2018-12-31", retry=True)
    assert r["score"]["day_error_days"] == 0 and r["score"]["window_excess_days"] > 300 and r["solved"] is False
    # a window entirely before the cause: the gap is the distance from its end to the cause start
    r = play("2018-08-20", "2018-08-25", retry=True)
    gap = (dt.date.fromisoformat(s0) - dt.date.fromisoformat("2018-08-25")).days
    assert r["score"]["day_error_days"] == gap and r["solved"] is False
    # reversed bounds are accepted and normalised
    r = play("2018-09-16", "2018-09-08", retry=True)
    assert r["score"]["window_days"] == 9
    # the best attempt kept for the player is the tight one-day answer (attempt 1)
    st = client.get(f"/api/session/{session_id}").json()
    assert st["played"][CODE]["best"]["attempt"] == 1


def test_rectangle_request_serves_the_rectangle(client, cfg, session_id):
    """A drawn rectangle: the fetched square is the model's request (args keep the 5-key schema plus rect_half_m),
    the served image is cropped to the rectangle, and the AOI polygon is the rectangle."""
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    sq = client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "sentinel2_rgb",
            "lat": 39.81,
            "lon": -111.66,
            "radius_m": 10000,
            "time": "2018-09-10",
        },
    ).json()
    rc = client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "sentinel2_rgb",
            "lat": 39.81,
            "lon": -111.66,
            "radius_m": 10000,
            "half_e_m": 10000,
            "half_n_m": 2500,
            "time": "2018-09-10",
        },
    ).json()
    assert sq["status"] == "ok" and rc["status"] == "ok"
    # same width; the height is the rectangle's 5 km in the served grid's own pixel size (the square itself may be
    # clipped to the frame on disk, so compare against metres per pixel, not against the square's height)
    gy = abs(rc["grid"]["transform"][4])
    assert rc["grid"]["width"] == sq["grid"]["width"]
    assert abs(rc["grid"]["height"] - 2 * 2500 / gy) <= 2 and rc["grid"]["height"] < sq["grid"]["height"]
    lat_span = abs(rc["corners"][0][1] - rc["corners"][3][1])
    assert 0.040 < lat_span < 0.050  # ~5 km in degrees of latitude
    # the rectangle's south edge lies north of the square's
    assert rc["aoi"]["coordinates"][0][0][1] > sq["aoi"]["coordinates"][0][0][1]
    # the served PNG really is cropped
    img = client.get(rc["image_url"]).content
    from io import BytesIO

    from PIL import Image

    w, h = Image.open(BytesIO(img)).size
    assert w == rc["grid"]["width"] and h == rc["grid"]["height"]
    # logged: the model's square schema, with the rectangle recorded next to it
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    reqs = [d for d in lines if d["action"] == "request_image"]
    assert list(reqs[-2]["args"]) == ["modality", "lat", "lon", "radius_m", "time"]
    assert list(reqs[-1]["args"]) == ["modality", "lat", "lon", "radius_m", "time", "rect_half_m"]
    assert reqs[-1]["args"]["rect_half_m"] == [10000.0, 2500.0] and reqs[-1]["args"]["radius_m"] == 10000.0


def test_cause_options_are_only_the_dataset_pairs(client, ds, session_id):
    """Every case offers exactly the cause classes that occur with its effect class in the dataset (the 17 class
    pairs) plus "cannot tell": the taxonomy's extra causes (dust, industrial...) are never shown."""
    import collections

    from geoseek_ui.data import dataset_pairs

    pairs = dataset_pairs(ds, client.app.state.cfg)
    seen_eff: set[str] = set()
    checked = 0
    for eid in ds.order:
        r = ds.records[eid]
        eff = r["effect_class"]
        if eff in seen_eff:
            continue
        seen_eff.add(eff)
        sid = client.post("/api/session").json()["session_id"]
        client.post(f"/api/session/{sid}/name", json={"name": "Pairs"})
        b = client.get(f"/api/pair/{eid}", params={"session_id": sid}).json()
        slugs = [o["slug"] for o in b["cause_options"]]
        # options are shuffled per case, so compare as sets
        assert slugs[-1] == "cannot_tell" and sorted(slugs[:-1]) == sorted(pairs[eff]), (eff, slugs)
        assert r["cause_class"] in slugs  # the dataset's own class name, e.g. "dam"
        checked += 1
    assert checked == len(pairs) >= 1
    # the taxonomy's extra smoke causes are not offered anywhere
    offered = collections.Counter(c for cs in pairs.values() for c in cs)
    assert "mineral_dust_emission" not in offered and "industrial_fire" not in offered


def test_session_state_codes_the_open_pair_once(client, session_id):
    """A pending pair's code in the session state is the case code, not the code of the code: the browser reopens
    `current` on every load, so a double-coded id would 404 every session with an unfinished case."""
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    code = client.get(f"/api/code/{EID}").json()["code"]
    st = client.get(f"/api/session/{session_id}").json()
    assert st["current"]["event_id"] == code
    assert list(st["pending"]) == [code] and st["pending"][code]["event_id"] == code
    assert client.get(f"/api/pair/{st['current']['event_id']}", params={"session_id": session_id}).status_code == 200
    client.post(f"/api/pair/{EID}/skip", json={"session_id": session_id})


def test_random_and_next_serve_only_cases_nobody_solved(client, session_id):
    """A case solved by anyone is never served by "random unplayed" / "next pair" while unsolved cases remain;
    the response says how many unsolved cases are left and whether it had to fall back."""
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(
        f"/api/pair/{EID}/request",
        json={
            "session_id": session_id,
            "modality": "modis",
            "lat": 39.81,
            "lon": -111.66,
            "radius_m": 10000,
            "time": "2018-09-11",
        },
    )
    client.post(
        f"/api/pair/{EID}/answer",
        json={
            "session_id": session_id,
            "cause_class": "wildfire_agricultural_burning",
            "pin": {"lat": 39.81, "lon": -111.66},
            "day": "2018-09-11",
        },
    )
    assert client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()["solved"] is True
    sid2 = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{sid2}/name", json={"name": "third player"})
    q = {"session_id": sid2, "data_type": "any"}
    answers = [client.get("/api/records/random", params=q).json() for _ in range(25)]
    assert CODE not in {a["code"] for a in answers}
    assert all(a["unsolved_left"] >= 1 for a in answers)
    # restricted to this very case's class pair with only solved cases left -> nothing is served (never a solved one)
    r = client.get(f"/api/pair/{EID}", params={"session_id": sid2}).json()
    eff = r["effect_class"]
    rows = client.get("/api/records", params={"effect_class": eff, "data_type": "any"}).json()["rows"]
    if all((x.get("stats") or {}).get("solved") for x in rows if x["code"] != CODE):
        assert client.get("/api/records/random", params={**q, "effect_class": eff}).status_code == 404


def test_skipped_cases_stay_unplayed_and_cases_with_a_verdict_are_never_served(client, session_id):
    """A skip leaves the case unplayed (random / next may serve it again); once the player gave a verdict on a
    case it is played and never served to them again."""
    eff = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()["effect_class"]
    client.post(f"/api/pair/{EID}/skip", json={"session_id": session_id})
    unplayed = client.get("/api/records", params={"session_id": session_id, "played": "unplayed", "data_type": "any"})
    assert CODE in {x["code"] for x in unplayed.json()["rows"]}
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "x", "day": "2018-09-11"})
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    played = client.get("/api/records", params={"session_id": session_id, "played": "played", "data_type": "any"})
    assert CODE in {x["code"] for x in played.json()["rows"]}
    q = {"session_id": session_id, "data_type": "any", "effect_class": eff}
    for _ in range(25):
        a = client.get("/api/records/random", params=q)
        assert a.status_code == 404 or a.json()["code"] != CODE


def test_random_serves_the_least_solved_cases_first(client, session_id):
    """ "random unplayed" spreads players over the corpus: a case already tried by someone is not served to a new
    player while cases with fewer tries exist (fewest solved first attempts, then fewest tries)."""
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    client.post(f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "x", "day": "2018-09-11"})
    client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id})
    assert client.get("/api/stats").json()["pairs"][EID]["tries"] >= 1
    sid2 = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{sid2}/name", json={"name": "second player"})
    q = {"session_id": sid2, "data_type": "any"}
    picks = {client.get("/api/records/random", params=q).json()["code"] for _ in range(25)}
    assert CODE not in picks and len(picks) > 1


def test_review_fetches_after_the_verdict_are_logged_apart_and_not_counted(client, cfg, session_id):
    """Once a case is confirmed it is locked, but pictures can still be fetched to review it: same request, logged
    as review_image, shown again on reopening (flagged), never counted; a retry starts a fresh count."""
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    req = {"session_id": session_id, "modality": "sentinel2_rgb", "lat": 39.81, "lon": -111.66, "radius_m": 10000}
    assert client.post(f"/api/pair/{EID}/request", json={**req, "time": "2018-09-10"}).json()["counted"] is True
    client.post(
        f"/api/pair/{EID}/answer",
        json={"session_id": session_id, "cause_class": "wildfire_agricultural_burning", "day": "2018-09-11"},
    )
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    assert rv["score"]["n_requests"] == 1
    # review fetch: allowed, flagged, not counted
    r = client.post(f"/api/pair/{EID}/request", json={**req, "time": "2018-09-10"}).json()
    assert r["status"] == "ok" and r["review"] is True and r["counted"] is False and r["n_requests"] == 1
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    assert [d["action"] for d in lines][-3:] == ["answer", "reveal", "review_image"]
    assert list(lines[-1]["args"]) == ["modality", "lat", "lon", "radius_m", "time"]
    assert lines[-1]["result"]["status"] == "ok"
    # the verdict and the personal numbers are unchanged
    st = client.get(f"/api/session/{session_id}").json()
    assert st["played"][CODE]["n_requests"] == 1 and st["played"][CODE]["score"]["n_requests"] == 1
    # reopening the locked case brings back the attempt's picture and the review picture, flagged
    b = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert "reveal" in b and [q.get("review", False) for q in b["requests"]] == [False, True]
    # a retry starts with no requests and counts afresh
    b2 = client.get(f"/api/pair/{EID}", params={"session_id": session_id, "retry": 1}).json()
    assert b2["attempt"] == 2 and b2["requests"] == []
    # a review fetch on a case never opened in this session is still refused
    sid2 = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{sid2}/name", json={"name": "Reviewer"})
    r2 = client.post(f"/api/pair/{EID}/request", json={**req, "session_id": sid2, "time": "2018-09-10"})
    assert r2.status_code == 409


def test_skipped_case_reopens_as_a_new_attempt_and_its_verdict_counts(client, session_id):
    """Skip a case, come back to it later: it opens as a fresh attempt (requests allowed), and its verdict is the
    first verdict on the case, so it counts globally."""
    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    assert client.post(f"/api/pair/{EID}/skip", json={"session_id": session_id}).json()["skipped"] is True
    tries0 = client.get("/api/stats").json()["pairs"].get(EID, {}).get("tries", 0)
    b = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert "reveal" not in b and b["attempt"] == 2 and b["requests"] == []
    req = {
        "session_id": session_id,
        "modality": "modis",
        "lat": 40.5,
        "lon": -111.0,
        "radius_m": 50000,
        "time": "2018-09-13",
    }
    assert client.post(f"/api/pair/{EID}/request", json=req).status_code == 200
    client.post(
        f"/api/pair/{EID}/answer", json={"session_id": session_id, "cause_class": "wildfire_agricultural_burning"}
    )
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    assert rv["attempt"] == 2 and rv["counted"] is True
    assert client.get("/api/stats").json()["pairs"][EID]["tries"] == tries0 + 1
    # now the case is locked: reopening shows the verdict, a request is a review fetch, a retry is personal
    b2 = client.get(f"/api/pair/{EID}", params={"session_id": session_id}).json()
    assert "reveal" in b2
    assert client.post(f"/api/pair/{EID}/request", json=req).json()["review"] is True


def test_view_actions_are_logged_in_time_order(client, session_id):
    """The timeline view, bringing a picture to the front and the fetched-only switch are part of the trajectory;
    a session file's lines are in time order."""
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    for action, args in (
        ("set_range", {"from": "2018-08-01", "to": "2018-10-01"}),
        ("bring_to_front", {"modality": "modis", "day": "2018-09-13", "image_url": None}),
        ("set_fetched_only", {"on": True}),
    ):
        r = client.post(f"/api/session/{session_id}/log", json={"event_id": EID, "action": action, "args": args})
        assert r.status_code == 200, action
    lines = [json.loads(x) for x in client.get(f"/api/session/{session_id}/export").text.splitlines()]
    assert [x["action"] for x in lines[-3:]] == ["set_range", "bring_to_front", "set_fetched_only"]
    ts = [x["t"] for x in lines]
    assert ts == sorted(ts)
    client.post(f"/api/pair/{EID}/skip", json={"session_id": session_id})


def test_client_actions_are_logged_under_the_real_event_id(client, cfg, session_id):
    """The browser logs view / zoom / timeline actions with the case code; the server stores them under the real
    event id, so one episode is one key in the log."""
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    for action, args in (
        ("set_view", {"lat": 39.8, "lon": -111.6, "zoom": 11.5, "bounds": [-112, 39.6, -111.2, 40]}),
        ("set_range", {"from": "2018-08-01", "to": "2018-10-01"}),
    ):
        r = client.post(f"/api/session/{session_id}/log", json={"event_id": CODE, "action": action, "args": args})
        assert r.status_code == 200
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    assert [d["event_id"] for d in lines if d["action"] in ("set_view", "set_range")] == [EID, EID]
    bad = {"event_id": "cnope000", "action": "set_view", "args": {}}
    assert client.post(f"/api/session/{session_id}/log", json=bad).status_code == 404


def test_new_client_actions_are_accepted_and_keyed_by_event_id(client, cfg, session_id):
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    acts = {
        "open_state": {
            "selected": ["modis"],
            "aoi": {"lat": 39.8, "lon": -111.6, "radius_m": 10000},
            "day": "2018-09-13",
            "viewport": {"w": 1440, "h": 900, "dpr": 2},
            "app_version": "abc1234",
        },
        "select_cause": {"cause_class": "volcanic_eruption"},
        "request_skipped": {"modalities": ["landsat_rgb"], "time": "2018-09-13", "reason": "no scene"},
        "visibility": {"state": "hidden"},
        "show_help": {},
    }
    for a, args in acts.items():
        assert (
            client.post(
                f"/api/session/{session_id}/log", json={"event_id": CODE, "action": a, "args": args}
            ).status_code
            == 200
        )
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    got = {d["action"]: d for d in lines if d["action"] in acts}
    assert set(got) == set(acts) and all(d["event_id"] == EID for d in got.values())


def test_next_priority_untried_then_unsolved_then_solved_and_players_get_different_cases(client, ds):
    """Random / next: untried by anyone first, then unsolved, then solved; a case another player has open right now is
    avoided within its tier; the brief carries the case status (counts only); the list is shown shuffled by code."""

    def player(name):
        sid = client.post("/api/session").json()["session_id"]
        client.post(f"/api/session/{sid}/name", json={"name": name})
        return sid

    a, b = player("Tier A"), player("Tier B")
    pa = client.get("/api/records/random", params={"session_id": a, "data_type": "any"}).json()
    assert pa["tier"] in ("untried", "unsolved", "solved")
    ba = client.get(f"/api/pair/{pa['code']}", params={"session_id": a}).json()
    assert (
        set(ba["status"]) == {"opened", "attempted", "solved", "unsolved", "tries"} and ba["status"]["opened"] is False
    )
    # B never gets A's open case while another case of the same tier is free
    picks = {
        client.get("/api/records/random", params={"session_id": b, "data_type": "any"}).json()["code"]
        for _ in range(30)
    }
    assert pa["code"] not in picks
    bb = client.get(f"/api/pair/{pa['code']}", params={"session_id": b}).json()
    assert bb["status"]["opened"] is True  # B sees that A is on it
    row = next(
        r for r in client.get("/api/records", params={"session_id": b}).json()["rows"] if r["code"] == pa["code"]
    )
    assert row["opened"] is True
    # A confirms; B still has it open: B sees nobody else on it, a third player sees B on it
    client.post(f"/api/pair/{pa['code']}/answer", json={"session_id": a, "cause_class": "x"})
    client.post(f"/api/pair/{pa['code']}/reveal", json={"session_id": a})
    assert client.get(f"/api/pair/{pa['code']}", params={"session_id": b}).json()["status"]["opened"] is False
    c = player("Tier C")
    st = client.get(f"/api/pair/{pa['code']}", params={"session_id": c}).json()["status"]
    assert st["opened"] is True and st["attempted"] is True and st["tries"] >= 1
    # the status never carries the answer
    assert not any(k in json.dumps(st) for k in ("cause", "time_start", "footprint"))
    # the list is shuffled: sorted by case code, not in data-file order
    codes = [r["code"] for r in client.get("/api/records", params={"data_type": "any"}).json()["rows"]]
    assert codes == sorted(codes) and len(codes) == len(ds.records)


def test_confidence_is_saved_with_the_answer(client, cfg, session_id):
    import json

    client.get(f"/api/pair/{EID}", params={"session_id": session_id})
    body = {"session_id": session_id, "cause_class": "wildfire_agricultural_burning", "day": "2018-09-11"}
    assert client.post(f"/api/pair/{EID}/answer", json={**body, "confidence": 11}).status_code == 400
    assert client.post(f"/api/pair/{EID}/answer", json={**body, "confidence": 7}).status_code == 200
    rv = client.post(f"/api/pair/{EID}/reveal", json={"session_id": session_id}).json()
    assert "confidence" not in rv["score"]  # it never changes the score
    lines = [json.loads(ln) for ln in (cfg.log_dir / f"{session_id}.jsonl").read_text().splitlines()]
    assert next(d for d in reversed(lines) if d["action"] == "answer")["args"]["confidence"] == 7
    votes = [json.loads(ln) for f in cfg.votes_dir.glob("*.jsonl") for ln in f.read_text().splitlines()]
    assert next(v for v in reversed(votes) if v["session_id"] == session_id)["answer"]["confidence"] == 7


def test_random_restricted_to_an_effect_class_keeps_the_class_and_the_priority(client, ds):
    sid = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{sid}/name", json={"name": "Same Class"})
    eff = ds.records[EID]["effect_class"]
    codes = {code_of(e) for e, r in ds.records.items() if r["effect_class"] == eff}
    for _ in range(15):
        pick = client.get("/api/records/random", params={"session_id": sid, "effect_class": eff}).json()
        assert pick["code"] in codes and pick["tier"] in ("untried", "unsolved", "solved")
