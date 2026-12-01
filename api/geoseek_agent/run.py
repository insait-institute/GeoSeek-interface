"""Runs a model on GeoSeek through any OpenAI-compatible chat API (vLLM, LMDeploy, OpenAI, ...).

    PYTHONPATH=api python -m geoseek_agent.run --model <model> --base-url http://localhost:8000/v1 --context 262144

One case is one conversation: the system prompt, the brief, then tool calls until the model answers. Every call of a
reply is run in order, and the pictures they return follow in the next message. A case ends when the model answers,
when its picture budget or its context is used up and it does not answer when asked once, or after 2,000 tool calls.
A case without an answer is closed as such. Cases that already have an answer under --name are skipped.

The picture budget is as many pictures as fit in the context next to the system prompt, the brief and a reserve for
the replies, at most 500; the driver measures the prompt and one picture on the server. --text-tools is for models
without a tool-calling format: the tools are described in the system prompt and each reply ends with one call.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from .episode import Episode, HttpBackend
from .tools import TOOLS, openai_tools

ROOT = Path(__file__).resolve().parents[2]
BUDGET_CAP = 500  # pictures per case
REPLY_RESERVE = 65536  # tokens of the context kept for replies (at most half the context)
REPLY_CAP = 16384  # tokens per reply
CALLS_PER_REPLY = 16
CALLS_PER_CASE = 2000
ANSWER_NOW = "Answer now: call answer."
NO_CALL = "No tool call found. Call one of the tools."
REPLY_CUT = f"Your reply was cut at {REPLY_CAP} tokens without a tool call. Think briefly, then call one of the tools."
TEXT_FORMAT = """TOOL CALL FORMAT
Each turn, think, then end your reply with exactly one tool call in this form:
<tool_call>
{"name": "<tool name>", "arguments": {<arguments>}}
</tool_call>
Only the first tool call of a reply is run. Its result comes back in the next message.
The tools and their arguments (JSON Schema):
""" + "\n".join(json.dumps(t, ensure_ascii=False) for t in TOOLS)

Chat = Callable[[list[dict]], dict]  # messages -> the chat completion (OpenAI format)


def png_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def system_text(ep: Episode, text_tools: bool) -> str:
    return ep.system_prompt().strip() + ("\n\n" + TEXT_FORMAT if text_tools else "")


def first_text_call(text: str) -> tuple[str | None, dict | None]:
    """The first <tool_call>{...}</tool_call> of a reply as (name, arguments); (None, None) when there is none."""
    text = text.rsplit("</think>", 1)[-1]
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    try:
        obj = json.loads(m.group(1)) if m else None
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("arguments"), dict):
        return None, None
    return obj.get("name"), obj["arguments"]


def play(chat: Chat, ep: Episode, context: int | None = None, text_tools: bool = False) -> str:
    """One case. Returns how it ended: answered, no_answer, context_full or call_limit."""
    ep.start()
    messages: list[dict] = [
        {"role": "system", "content": system_text(ep, text_tools)},
        {"role": "user", "content": ep.brief_text()},
    ]
    reserve = min(REPLY_RESERVE, context // 2) if context else 0
    used, n_calls, asked, status = 0, 0, False, None
    while status is None:
        room = context - used - 200 if context else None
        if ep.n_pictures >= ep.budget or (room is not None and room < reserve + 4000):
            if asked or (room is not None and room < 1500):
                status = "no_answer" if asked else "context_full"
                break
            messages.append({"role": "user", "content": ANSWER_NOW})
            asked = True
        out = chat(messages)
        msg, finish = out["choices"][0]["message"], out["choices"][0].get("finish_reason")
        usage = out.get("usage") or {}
        used = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        content = msg.get("content") or ""
        reasoning = {k: msg[k] for k in ("reasoning", "reasoning_content") if msg.get(k)}  # stays in the history
        if text_tools:
            name, args = first_text_call(content)
            calls = [] if name is None else [{"id": None, "function": {"name": name, "arguments": args}}]
        else:
            calls = (msg.get("tool_calls") or [])[:CALLS_PER_REPLY]
        if not calls:
            cut = finish == "length"
            messages.append({"role": "assistant", "content": "(reply cut)" if cut else content or "(no reply)"})
            messages.append({"role": "user", "content": REPLY_CUT if cut else NO_CALL})
            continue
        if text_tools:
            messages.append({"role": "assistant", "content": content, **reasoning})
        else:
            messages.append({"role": "assistant", "content": content or None, **reasoning, "tool_calls": calls})
        texts, pictures = [], []
        for c in calls:
            n_calls += 1
            name, args = c["function"]["name"], c["function"].get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
                if not isinstance(args, dict):
                    raise ValueError("the arguments are not an object")
            except ValueError as e:
                text, done = f"ERROR: the arguments are not valid JSON ({e}); nothing was done.", False
            else:
                res = ep.call(name, args)
                text, done = res.text, res.done
                pictures += res.images
            if text_tools:
                texts.append(f"RESULT of {name}:\n{text}")
            else:
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            if done:
                return "answered"
        images = [png_part(p) for p in pictures]
        if text_tools:
            messages.append({"role": "user", "content": [{"type": "text", "text": "\n\n".join(texts)}, *images]})
        elif pictures:
            messages.append({"role": "user", "content": [{"type": "text", "text": "Pictures:"}, *images]})
        if n_calls >= CALLS_PER_CASE:
            status = "call_limit"
    ep.no_answer()
    return status


class Server:
    """An OpenAI-compatible chat API."""

    def __init__(self, base_url: str, model: str, api_key: str | None, seed: int | None, text_tools: bool):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        timeout = httpx.Timeout(3600, connect=30)
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self.body: dict[str, Any] = {"model": model, **({} if seed is None else {"seed": seed})}
        self.tools = {} if text_tools else {"tools": openai_tools()}

    def chat(self, messages: list[dict], max_tokens: int = REPLY_CAP, tools: bool = True) -> dict:
        body = {**self.body, **(self.tools if tools else {}), "messages": messages, "max_tokens": max_tokens}
        r = self.http.post("/chat/completions", json=body)
        r.raise_for_status()
        return r.json()

    def budget(self, system: str, brief: str, context: int) -> int:
        """As many pictures as fit in the context, at most BUDGET_CAP."""
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (1000, 1000), (90, 120, 80)).save(buf, "PNG")

        def tokens(messages: list[dict]) -> int:
            return self.chat(messages, max_tokens=1, tools=False)["usage"]["prompt_tokens"]

        text = [{"type": "text", "text": "Describe."}]
        per_picture = tokens([{"role": "user", "content": [*text, png_part(buf.getvalue())]}]) - tokens(
            [{"role": "user", "content": text}]
        )
        prompt = tokens([{"role": "system", "content": system}, {"role": "user", "content": brief}])
        return max(1, min(BUDGET_CAP, (context - prompt - min(REPLY_RESERVE, context // 2)) // per_picture))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True, help="the chat API, e.g. http://localhost:8000/v1")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--backend", default="http://127.0.0.1:8100", help="the GeoSeek backend (api/run_backend.sh)")
    ap.add_argument("--context", type=int, default=None, help="the model's context window in tokens")
    ap.add_argument("--budget", type=int, default=0, help="pictures per case (default: computed from --context)")
    ap.add_argument("--name", default=None, help="the name the answers are filed under (default: the model)")
    ap.add_argument("--cases", default=None, help="a file of event ids, one per line (default: the test set)")
    ap.add_argument("--concurrency", type=int, default=8, help="cases played at once")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--text-tools", action="store_true", help="for models without a tool-calling format")
    ap.add_argument("--votes-dir", default=str(ROOT / "api" / "runs" / "votes"), help="the backend's votes_dir")
    a = ap.parse_args()
    if not a.context and not a.budget:
        ap.error("give --context (the budget is computed from it) or --budget")

    name = a.name or a.model
    backend = HttpBackend(a.backend, timeout_s=600)
    server = Server(a.base_url, a.model, a.api_key, a.seed, a.text_tools)
    if a.cases:
        ids = [line.strip() for line in open(a.cases) if line.strip()]
    else:
        ids = [json.loads(line)["event_id"] for line in gzip.open(ROOT / "data" / "test.jsonl.gz", "rt")]
    budget = a.budget
    if not budget:
        probe = Episode(backend, ids[0], "_probe", 1)
        probe.start()  # reads the brief only: nothing is filed
        budget = server.budget(system_text(probe, a.text_tools), probe.brief_text(), a.context)
    votes = Path(a.votes_dir) / (re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") + ".jsonl")
    done = {json.loads(line)["event_id"] for line in open(votes) if line.strip()} if votes.exists() else set()
    todo = [e for e in ids if e not in done]
    print(f"{name}: budget {budget} pictures; {len(todo)} of {len(ids)} cases to play", flush=True)

    lock, n = threading.Lock(), [0]

    def one(event_id: str) -> None:
        ep = Episode(backend, event_id, name, budget)
        status = play(server.chat, ep, a.context, a.text_tools)
        with lock:
            n[0] += 1
            print(f"{n[0]}/{len(todo)} {event_id} {status}, {ep.n_pictures} pictures", flush=True)

    with ThreadPoolExecutor(a.concurrency) as pool:
        list(pool.map(one, todo))


if __name__ == "__main__":
    main()
