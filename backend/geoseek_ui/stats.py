"""The human benchmark: a few numbers per case in one small file, updated at every reveal.

The server keeps nothing else for the benchmark. A *try* is one reveal. It is *solved* when all three answers were
right (cause class, date inside the cause window, pin inside the cause footprint) after at least one image was
requested; a right class with date or place off is *partly*; a right class with no request is a *guess*.
Importing a progress file never touches this file, so a player re-uploading their own log is not counted twice.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .scoring import attempt_rank, is_solved

EMPTY = {
    "tries": 0,
    "solved": 0,
    "partly": 0,
    "guessed": 0,
    "min_requests": None,
    "sum_requests_solved": 0,
    "sum_requests_all": 0,
    "sum_pin_km": 0.0,
    "n_pin": 0,
    "sum_day_error": 0,
    "n_day": 0,
}


class Benchmark:
    def __init__(self, path: Path, log_dir: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, Any]] = {}
        if path.exists():
            self.data = json.loads(path.read_text()).get("pairs", {})
        elif log_dir is not None:
            self.rebuild_from_logs(log_dir)

    # ---- recording
    def record(
        self,
        event_id: str,
        score: dict[str, Any],
        reviewer: str | None = None,
        session_id: str | None = None,
        t: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            a = self.data.setdefault(event_id, dict(EMPTY))
            a.setdefault("partly", 0)  # entries written before the field existed
            n = int(score.get("n_requests") or 0)
            a["tries"] += 1
            # the best first attempt so far on this case, by the same rank as personal bests:
            # right cause, then closeness in date and place weighted equally, then fewest requests
            prev = a.get("best")
            if prev is None or attempt_rank(score) < attempt_rank(prev.get("score")):
                a["best"] = {
                    "score": dict(score),
                    "reviewer": reviewer,
                    "session_id": session_id,
                    "t": t,
                    "solved": is_solved(score),
                }
            a["sum_requests_all"] += n
            # how far off people were, over every counted attempt that placed a pin / picked a day
            # (a solved attempt is 0 km / 0 days by definition, so these only mean something over all tries)
            if score.get("pin_km") is not None:
                a["sum_pin_km"] += float(score["pin_km"])
                a["n_pin"] += 1
            if score.get("day_error_days") is not None:
                a["sum_day_error"] += int(score["day_error_days"])
                a["n_day"] += 1
            if score.get("class_correct") is True:
                if n == 0:
                    a["guessed"] += 1
                elif not is_solved(score):
                    a["partly"] += 1  # right cause, but date or place off
                else:
                    a["solved"] += 1
                    a["sum_requests_solved"] += n
                    a["min_requests"] = n if a["min_requests"] is None else min(a["min_requests"], n)
            self._save()
            return self.view(event_id)

    def claim(self, session_id: str, name: str) -> int:
        """A name typed after playing: best-first entries made by this session while anonymous get the name."""
        n = 0
        with self._lock:
            for a in self.data.values():
                b = a.get("best")
                if b and b.get("session_id") == session_id and not b.get("reviewer"):
                    b["reviewer"] = name
                    n += 1
            if n:
                self._save()
        return n

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(
            tmp, "w"
        ) as fh:  # write the whole file, fsync, then atomically replace: never a half-written benchmark
            fh.write(json.dumps({"pairs": self.data}, indent=0))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def rebuild_from_logs(self, log_dir: Path) -> int:
        """One-time migration: fold every counted (first-attempt) verdict of every session log into the file,
        in the order they were cast."""
        n = 0
        seen: set[tuple] = set()
        for t, name, d, imported in _verdicts(log_dir):
            if imported:  # "import progress" never re-counts
                continue
            # a verbatim copy from a log imported before the marker line existed: same case, time, attempt AND score
            # (two players can confirm the same case in the same millisecond; their scores differ)
            key = (
                d.get("event_id"),
                t,
                (d.get("args") or {}).get("attempt"),
                json.dumps(d["result"]["score"], sort_keys=True),
            )
            if key in seen:
                continue
            seen.add(key)
            # only first attempts count globally: retries know the answer (same rule as the live path)
            counted = d["result"].get("counted")
            if counted is None:
                counted = int((d.get("args") or {}).get("attempt") or 1) == 1
            if not counted:
                continue
            self.record(d["event_id"], d["result"]["score"], name, d["_sid"], t)
            n += 1
        if n == 0:
            self._save()
        return n

    # ---- reading
    def view(self, event_id: str) -> dict[str, Any] | None:
        a = self.data.get(event_id)
        if not a:
            return None
        return {
            "tries": a["tries"],
            "solved": a["solved"],
            "partly": a.get("partly", 0),
            "guessed": a["guessed"],
            "ever_solved": a["solved"] > 0,
            "min_requests": a["min_requests"],
            "avg_requests_solved": round(a["sum_requests_solved"] / a["solved"], 1) if a["solved"] else None,
            "avg_requests_per_try": round(a["sum_requests_all"] / a["tries"], 1) if a["tries"] else None,
            "mean_pin_km": round(a["sum_pin_km"] / a["n_pin"], 1) if a["n_pin"] else None,
            "mean_day_error": round(a["sum_day_error"] / a["n_day"], 1) if a["n_day"] else None,
            "best": (
                {
                    "score": b["score"],
                    "reviewer": b.get("reviewer"),
                    "t": b.get("t"),
                    "solved": b.get("solved", is_solved(b["score"])),
                }
                if (b := a.get("best"))
                else None
            ),
        }

    def per_pair(self) -> dict[str, dict[str, Any]]:
        return {eid: v for eid in self.data if (v := self.view(eid)) is not None}

    def overall(self) -> dict[str, Any]:
        pp = self.per_pair()
        tries = sum(v["tries"] for v in pp.values())
        solved = sum(v["solved"] for v in pp.values())
        sr = sum(a["sum_requests_solved"] for a in self.data.values())
        return {
            "cases_tried": len(pp),
            "cases_solved": sum(1 for v in pp.values() if v["ever_solved"]),
            "tries": tries,
            "solved": solved,
            "solve_rate": round(solved / tries, 3) if tries else None,
            "avg_requests_solved": round(sr / solved, 1) if solved else None,
        }


def _verdicts(log_dir: Path) -> list[tuple[str, str | None, dict, bool]]:
    """Every verdict in every session log, oldest first: (t, name, line, imported). `name` is the reviewer name that
    applies to it: the name current when it was cast, or, for verdicts cast before any name was typed, the session's
    first name (what the live path does in claim()). `imported` marks verbatim copies brought in by "import progress"
    (lines older than the file's `import` marker). Chronological order matters: equal-ranked bests keep the earlier
    one, as the live path did."""
    out: list[tuple[str, str | None, dict, bool]] = []
    for p in sorted(log_dir.glob("*.jsonl")):
        text = p.read_text()
        name = _first_name(text)
        imported_before: str | None = None
        for line in text.splitlines():
            if '"set_name"' not in line and '"reveal"' not in line and '"import"' not in line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("action") == "import":
                imported_before = d.get("t")
            elif d.get("action") == "set_name":
                name = (d.get("args") or {}).get("name")
            elif d.get("action") == "reveal" and isinstance(d.get("result"), dict) and d["result"].get("score"):
                d["_sid"], d["_path"] = p.stem, p
                t = d.get("t") or ""
                out.append((t, name, d, bool(imported_before and t < imported_before)))
    out.sort(key=lambda x: (x[0], x[3]))  # by time; on equal times the original verdict before its imported copy
    return out


def _first_name(text: str) -> str | None:
    """The first reviewer name set in a session log, or None."""
    for line in text.splitlines():
        if '"set_name"' not in line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("action") == "set_name":
            return (d.get("args") or {}).get("name") or None
    return None


def _answer_before(path: Path, t: str, event_id: str) -> dict | None:
    """The last `answer` logged for this pair before time t in this session file."""
    ans = None
    for line in path.read_text().splitlines():
        if '"answer"' not in line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("action") == "answer" and d.get("event_id") == event_id and d["t"] <= t:
            ans = d.get("args")
    return ans


class BestBook:
    """Per reviewer name, per case: the best attempt so far (right cause, then date and place equally, then
    requests), with the session and answer that made it. One small JSON file next to benchmark.json, locally and
    on the server alike."""

    def __init__(self, path: Path, log_dir: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, Any]] = json.loads(path.read_text()).get("best", {}) if path.exists() else {}
        if not path.exists() and log_dir is not None:
            self.rebuild_from_logs(log_dir)

    def rebuild_from_logs(self, log_dir: Path) -> int:
        """One-time migration: fold every verdict of every session log (with its reviewer name) into the book,
        in the order they were cast."""
        n = 0
        for t, name, d, _imported in _verdicts(log_dir):  # copies too: same name + same score is a no-op,
            attempt = int((d.get("args") or {}).get("attempt") or 1)  # a new name on them is what claim() does
            # the attempt's answer is the last `answer` line before this reveal in the same log
            self.record(
                name,
                d["event_id"],
                attempt,
                d["result"]["score"],
                _answer_before(d["_path"], t, d["event_id"]),
                d["_sid"],
                t,
            )
            n += 1
        return n

    def record(
        self, name: str | None, event_id: str, attempt: int, score: dict, answer: dict | None, session_id: str, t: str
    ) -> bool:
        from .scoring import attempt_rank

        key = (name or "").strip() or f"anonymous:{session_id}"
        with self._lock:
            book = self.data.setdefault(key, {})
            cur = book.get(event_id)
            if cur is not None and attempt_rank(cur["score"]) <= attempt_rank(score):
                return False
            book[event_id] = {
                "attempt": attempt,
                "score": score,
                "answer": answer,
                "session_id": session_id,
                "t": t,
                "solved": is_solved(score),
            }
            tmp = self.path.with_suffix(".tmp")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w") as fh:
                fh.write(json.dumps({"best": self.data}, indent=0))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            return True

    def claim(self, session_id: str, name: str) -> int:
        """Move this session's anonymous bests under the name (keeping whichever ranks better per case)."""
        from .scoring import attempt_rank

        anon = f"anonymous:{session_id}"
        with self._lock:
            moved = self.data.pop(anon, None)
        if not moved:
            return 0
        n = 0
        for eid, b in moved.items():
            cur = self.data.get((name or "").strip(), {}).get(eid)
            if cur is None or attempt_rank(b["score"]) < attempt_rank(cur["score"]):
                self.record(name, eid, b["attempt"], b["score"], b.get("answer"), b["session_id"], b["t"])
            n += 1
        return n

    def for_name(self, name: str) -> dict[str, Any]:
        return self.data.get((name or "").strip(), {})
