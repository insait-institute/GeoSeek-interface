"""Every confirmed answer is appended to <votes_dir>/<reviewer>.jsonl the moment it is cast: one line with the case,
the attempt, the answer, the verdict and the session. The reviewer is the name the player typed (or "anonymous").
The app only ever appends to it."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def slug(name: str | None) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return s[:96] or "anonymous"


def append_vote(
    votes_dir: Path,
    name: str | None,
    event_id: str,
    attempt: int,
    answer: dict | None,
    score: dict,
    session_id: str,
    counted: bool,
    claimed_from: str | None = None,
    t: str | None = None,
) -> Path:
    """One line per confirmed answer. `claimed_from` marks a verdict cast before the player typed a name and
    re-filed under it afterwards (the original anonymous line stays; dedupe on session_id + event_id + attempt)."""
    votes_dir.mkdir(parents=True, exist_ok=True)
    path = votes_dir / f"{slug(name)}.jsonl"
    line: dict[str, Any] = {
        "t": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "reviewer": (name or "").strip() or "anonymous",
        "session_id": session_id,
        "event_id": event_id,
        "attempt": attempt,
        "counted_in_benchmark": counted,
        "answer": answer,
        "score": score,
    }
    if claimed_from is not None:
        line["claimed_later_from"] = claimed_from
        line["cast_at"] = t
    with _lock, open(path, "a") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path
