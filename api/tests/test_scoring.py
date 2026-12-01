"""The scoring definitions on hand-made cases (no network, no backend)."""

from __future__ import annotations

import datetime as dt
import json

from geoseek_agent.scoring import Case, aggregate, normalise, read_answers, score_case


def case(cause="vessel_discharge", effect="oil_slick", half_deg=0.01, start="2020-01-10", end="2020-01-19"):
    ring = [[-half_deg, -half_deg], [half_deg, -half_deg], [half_deg, half_deg], [-half_deg, half_deg]]
    ring.append(ring[0])
    track = [{"from": start, "to": end, "geometry": {"type": "Polygon", "coordinates": [ring]}}]
    return Case(
        {
            "event_id": "e",
            "effect_class": effect,
            "cause_class": cause,
            "cause": {"time_start": start, "time_end": end, "track": track},
        }
    )


def line(cause, lat, lon, d0, d1=None, event_id="e", t="1"):
    pin = None if lat is None else {"lat": lat, "lon": lon}
    answer = {"cause_class": cause, "pin": pin, "day_from": d0, "day_to": d1 or d0}
    return {"event_id": event_id, "t": t, "answer": answer, "score": {"n_requests": 3, "pixels": 2_000_000}}


def vote(*args):
    return normalise(line(*args))


def test_viop_counts_the_days_on_the_cause():
    c = case()
    assert score_case(c, vote("vessel_discharge", 0, 0, "2020-01-12"), set())["vIoP"] == 1
    # a 20-day answer window: 10 of its days are the cause's
    assert score_case(c, vote("vessel_discharge", 0, 0, "2020-01-05", "2020-01-24"), set())["vIoP"] == 0.5
    # the right days, a point off the footprint
    assert score_case(c, vote("vessel_discharge", 1, 0, "2020-01-12"), set())["vIoP"] == 0
    # a wrong cause type scores -1 and nothing else
    s = score_case(c, vote("offshore_installation_release", 0, 0, "2020-01-12"), set())
    assert s["cause_score"] == -1 and s["vIoP"] == 0


def test_single_cause_effects_and_no_answer():
    c = case(cause="ice_shelf_calving", effect="drifting_iceberg")
    s = score_case(c, vote("cannot_tell", 0, 0, "2020-01-12"), {"drifting_iceberg"})
    assert s["cause_score"] is None and s["vIoP"] == 1  # nothing to choose: the cause type is given
    na = normalise({"event_id": "e", "answer": {"cause_class": None, "pin": None, "day_from": None, "day_to": None}})
    s = score_case(case(), na, set())
    assert na["no_answer"] and na["cause"] == "cannot_tell" and s["cause_score"] == 0 and s["vIoP"] == 0
    assert score_case(case(), vote("cannot_tell", None, None, None), set())["cause_score"] == 0


def test_scores_average_over_cause_types_then_effects():
    row = {"cls": ("a", "x"), "no_answer": False, "cause_score": 1, "vIoP": 1, "progress": 1, "pictures": 1, "Mpx": 1}
    rows = [row] * 3 + [{**row, "cls": ("a", "y"), "vIoP": 0}, {**row, "cls": ("b", "z"), "vIoP": 0}]
    g = aggregate(rows)
    # effect a: the mean of its cause types (1 + 0) / 2; effect b: 0; overall the mean of the effects
    assert g["per_effect"]["a"]["vIoP"] == 0.5 and g["scores"]["vIoP"] == 0.25
    assert g["zero_vIoP_cause_types"] == 2 and g["n"] == 5
    json.dumps(g)


def test_goal_progress():
    c = case()  # a footprint of about 2.2 km at (0, 0), window 2020-01-10..19
    c.start = (0.0, 1.0, dt.date(2020, 3, 9))  # about 110 km east, 50 days after the window

    def s(lat, lon, d0, d1=None):
        return score_case(c, vote("vessel_discharge", lat, lon, d0, d1), set())["progress"]

    assert s(0.0, 0.0, "2020-01-15") == 1.0  # on the cause
    assert s(0.0, 1.0, "2020-03-09") == 0.0  # the start itself
    assert abs(s(0.0, 0.0, "2020-02-08") - 0.6) < 1e-9  # the right place, 20 of the 50 days still to go
    assert s(0.0, 0.0, "2020-01-15", "2020-02-08") < 1.0  # a window reaching outside the cause
    assert score_case(c, vote("dam", 0.0, 0.0, "2020-01-15"), set())["progress"] == 0.0  # a wrong cause type
    c.start = (0.0, 0.0, dt.date(2020, 1, 12))  # the start already on the cause: all or nothing
    assert s(0.0, 0.0, "2020-01-12") == 1.0 and s(0.0, 0.5, "2020-01-12") == 0.0


def test_an_answer_file_gives_one_answer_per_case(tmp_path):
    f = tmp_path / "votes.jsonl"
    lines = [line("vessel_discharge", 0, 0, "2020-01-12"), line("dam", 5, 5, "2020-01-12", t="2")]
    f.write_text("\n".join(json.dumps(x) for x in lines + [line("dam", 0, 0, "2020-01-12", event_id="other")]))
    answers = read_answers([str(f)], {"e": case()})
    assert list(answers) == ["e"] and answers["e"]["cause"] == "vessel_discharge"
