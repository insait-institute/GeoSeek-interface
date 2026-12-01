"""JSONL session logs: {t, event_id, action, args, result} per line; a session's state is a replay of its file."""

from __future__ import annotations

import datetime as dt
import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any

from .scoring import attempt_rank as _rank
from .scoring import is_solved


def n_counted(requests: list[dict]) -> int:
    """Requests that count: the ones that returned a picture. Asking for a day with no scene is logged but costs
    nothing (a player cannot always know beforehand, and an empty answer teaches nothing)."""
    return sum(1 for q in requests if isinstance(q.get("result"), dict) and q["result"].get("status") == "ok")


# Every player action is logged, not only the answer: the full trajectory is the training record.
ACTIONS = {
    "open_pair",
    "request_image",
    "review_image",  # a picture fetched AFTER the verdict, to review the case: same args/result, never counted
    "toggle_layer",
    "set_time",
    "answer",
    "reveal",
    "skip",
    "set_name",
    "set_view",  # the map viewport after a pan/zoom: {lat, lon, zoom, bounds}
    "place_pin",  # a pin placed (before confirming): {lat, lon}
    "select_modality",  # a modality ticked/unticked for the next request: {modality, selected}
    "set_square",  # the request square changed: {lat, lon, radius_m}
    "set_window",  # the answer time window changed on the timeline / in the panel: {day_from, day_to}
    "import",  # first line of a session made from an imported file: {lines}; everything before its time is a copy
    "set_range",  # the timeline's view changed (zoom / pan): {from, to}
    "bring_to_front",  # a picture brought to the top of the map: {modality, day, image_url} (or a sensor's pictures)
    "set_fetched_only",  # the timeline's "fetched only" stepping switch: {on}
    "open_state",  # starting state of an episode: {selected, aoi, day, answer, viewport, app_version}
    "select_cause",  # a cause option chosen (before confirming): {cause_class}
    "request_skipped",  # ticked sensors not asked: {modalities, time, reason (no scene / already fetched), aoi}
    "visibility",  # the tab was hidden / shown: {state}
    "show_help",  # the reference was opened
    "show_guide",  # the search guide (hover on (i)) shown {open: true} / hidden {open: false, ms}
}

# One lock for all appends: the timestamp is taken and the line written under it, so lines of a session file are
# always in time order even when two requests arrive at the same moment.
_APPEND_LOCK = threading.Lock()


def attempt_rank(x: dict) -> tuple:
    return _rank(x.get("score"))


class SessionStore:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

    def path(self, sid: str) -> Path:
        if not sid.replace("-", "").replace("_", "").isalnum():
            raise ValueError("bad session id")
        return self.log_dir / f"{sid}.jsonl"

    def create(self) -> str:
        sid = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        self.path(sid).touch()
        return sid

    def import_lines(self, text: str) -> tuple[str, int]:
        """A new session made from an exported log: every line must be a well-formed action line. Returns (sid, n)."""
        rows = []
        for i, ln in enumerate(text.splitlines(), 1):
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except json.JSONDecodeError as e:
                raise ValueError(f"line {i}: not JSON") from e
            if not isinstance(d, dict) or set(d) != {"t", "event_id", "action", "args", "result"}:
                raise ValueError(f"line {i}: expected keys t, event_id, action, args, result")
            if d["action"] not in ACTIONS:
                raise ValueError(f"line {i}: unknown action {d['action']!r}")
            rows.append(json.dumps(d, ensure_ascii=False))
        if not rows:
            raise ValueError("empty log")
        sid = self.create()
        marker = {
            "t": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "event_id": None,
            "action": "import",
            "args": {"lines": len(rows)},
            "result": None,
        }
        with open(self.path(sid), "w") as fh:  # same durability as append(): flushed and fsynced before we answer
            fh.write(json.dumps(marker, ensure_ascii=False) + "\n" + "\n".join(rows) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return sid, len(rows)

    def exists(self, sid: str) -> bool:
        return self.path(sid).exists()

    def append(self, sid: str, event_id: str | None, action: str, args: dict[str, Any], result: Any) -> dict:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action}")
        with _APPEND_LOCK:
            line = {
                "t": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "event_id": event_id,
                "action": action,
                "args": args,
                "result": result,
            }
            with open(self.path(sid), "a") as fh:  # append + flush + fsync: a confirmed action survives a crash
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return line

    def lines(self, sid: str) -> list[dict]:
        p = self.path(sid)
        if not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]

    def state(self, sid: str) -> dict[str, Any]:
        """Attempts per pair. A pair may be opened again after its verdict (a retry): that starts a new attempt with
        its own requests, answer and score. `pending` = pairs with an unfinished attempt; `played` = pairs with at
        least one finished attempt (summary of the latest, plus counts); `current` = the last opened pending pair."""
        attempts: dict[str, list[dict[str, Any]]] = {}
        current_id: str | None = None
        name: str | None = None
        for ln in self.lines(sid):
            a, eid = ln["action"], ln["event_id"]
            if a == "set_name":
                name = (ln["args"] or {}).get("name") or None
                continue
            if eid is None:
                continue
            lst = attempts.setdefault(eid, [])
            last = lst[-1] if lst else None
            if a == "open_pair":
                if last is None or last["finished"]:
                    lst.append(
                        {
                            "n": len(lst) + 1,
                            "opened_at": ln["t"],
                            "requests": [],
                            "review": [],  # pictures fetched after the verdict, for reviewing: never counted
                            "answer": None,
                            "finished": None,
                            "finished_at": None,
                            "score": None,
                        }
                    )
                current_id = eid
            elif a == "review_image":
                if last is not None and last["finished"]:
                    last.setdefault("review", []).append({"args": ln["args"], "result": ln["result"], "t": ln["t"]})
            elif last is not None and not last["finished"]:
                if a == "request_image":
                    last["requests"].append({"args": ln["args"], "result": ln["result"], "t": ln["t"]})
                elif a == "answer":
                    last["answer"] = ln["args"]
                elif a in ("reveal", "skip"):
                    last["finished"] = a
                    last["finished_at"] = ln["t"]
                    last["score"] = (ln["result"] or {}).get("score")
                    if current_id == eid:
                        current_id = None
        pending = {
            eid: {"event_id": eid, **lst[-1]} for eid, lst in attempts.items() if lst and not lst[-1]["finished"]
        }
        played: dict[str, dict[str, Any]] = {}
        for eid, lst in attempts.items():
            done = [x for x in lst if x["finished"]]
            if not done:
                continue
            latest = done[-1]
            best = min((x for x in done if x["finished"] == "reveal" and x["score"]), key=attempt_rank, default=None)
            solved_reqs = [
                n_counted(x["requests"])
                for x in done
                if x["finished"] == "reveal" and x["score"] and is_solved(x["score"])
            ]
            played[eid] = {
                "action": latest["finished"],
                "t": latest["finished_at"],
                "score": latest["score"],
                "answer": latest["answer"],
                "n_requests": n_counted(latest["requests"]),
                "attempts": len(done),
                "verdicts": sum(x["finished"] == "reveal" for x in done),
                "ever_solved": bool(solved_reqs),
                "best_requests": min(solved_reqs) if solved_reqs else None,
                # the person's best attempt on this question: right cause first, then closeness in date and
                # place weighted equally, then fewest requests
                "best": {
                    "attempt": best["n"],
                    "score": best["score"],
                    "answer": best["answer"],
                    "finished_at": best["finished_at"],
                }
                if best
                else None,
            }
        return {
            "session_id": sid,
            "name": name,
            "played": played,
            "pending": pending,
            "attempts": attempts,
            "current": pending.get(current_id) if current_id else None,
        }

    def attempt_rows(self, sid: str) -> list[dict[str, Any]]:
        """One flat row per finished attempt, newest first: the personal history table. `best` marks, per case, the
        attempt that ranks first (right cause, then date and place equally, then requests)."""
        rows = []
        st = self.state(sid)
        for eid, lst in st["attempts"].items():
            best_n = (st["played"].get(eid, {}).get("best") or {}).get("attempt")
            for x in lst:
                if not x["finished"]:
                    continue
                sc = x["score"] or {}
                rows.append(
                    {
                        "event_id": eid,
                        "attempt": x["n"],
                        "best": x["n"] == best_n,
                        "opened_at": x["opened_at"],
                        "finished_at": x["finished_at"],
                        "outcome": x["finished"],
                        "n_requests": n_counted(x["requests"]),
                        "n_asked": len(x["requests"]),  # incl. requests that returned nothing
                        "score": x["score"],  # the full stored score (all fields), for re-filing and exports
                        "class_correct": sc.get("class_correct"),
                        "pin_km": sc.get("pin_km"),
                        "day_error_days": sc.get("day_error_days"),
                        "answer": x["answer"],
                        "requests": [q["args"] for q in x["requests"]],
                    }
                )
        rows.sort(key=lambda r: r["finished_at"] or "", reverse=True)
        return rows

    def find_by_name(self, name: str) -> str | None:
        """The most recently modified session that carries this reviewer name (case-insensitive)."""
        want = name.strip().lower()
        best: tuple[float, str] | None = None
        for p in self.log_dir.glob("*.jsonl"):
            try:
                text = p.read_text()
            except OSError:
                continue
            if '"set_name"' not in text:
                continue
            found = None
            for ln in text.splitlines():
                if '"set_name"' in ln:
                    try:
                        d = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if d.get("action") == "set_name":
                        found = (d.get("args") or {}).get("name")
            if found and found.strip().lower() == want:
                m = p.stat().st_mtime
                if best is None or m > best[0]:
                    best = (m, p.stem)
        return best[1] if best else None

    def requests_for(self, sid: str, event_id: str) -> list[dict]:
        return self.state(sid)["pending"].get(event_id, {}).get("requests", [])

    def last_attempt(self, sid: str, event_id: str) -> dict | None:
        """The most recent attempt on a pair, finished or not."""
        lst = self.state(sid)["attempts"].get(event_id) or []
        return lst[-1] if lst else None
