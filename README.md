# GeoSeek

GeoSeek is a benchmark for planetary search: given an effect observed from orbit, find the event that caused it by
searching satellite archives across space, time and sensors. This repository holds the GeoSeek environment:

- the **web interface** in which humans solve GeoSeek cases,
- the **harness** through which models solve them with tool calls,
- the **scorer**, and
- the **data**: 10,239 cause–effect pairs, of which 1,019 reviewed pairs form the test set.

Humans and models use the same backend, so they receive the same brief and the same imagery, and are scored the same
way.

## The task

A case starts with a brief: the effect type and its description, a start point on the effect and a start day in its
window, the possible cause types plus *cannot tell*, and the days with imagery near the start. The solver answers with
a cause type, a point on the cause, and a day or a window of days.

The only evidence is imagery, and the solver must ask for it. The environment serves five sensors from live archives,
for any place and any day since each began:

| sensor | kind | resolution | from |
|---|---|---|---|
| MODIS | optical, daily | 250–350 m | 2000 |
| VIIRS | optical, daily | 250–350 m | 2018 |
| Landsat 8/9 | optical, every few days | 10–30 m | 2013 |
| Sentinel-2 | optical, every few days | 10–30 m | 2015 |
| Sentinel-1 | radar, through cloud and darkness | 10 m | 2015 |

Positions are given in kilometres from the start point and dates in days from the start day. The solver never sees
coordinates, calendar dates, place names, a basemap or sensor names, so it cannot recall a known event from memory.

## Setup

Needs Python 3.11+ and, for the web interface, Node 20+. Imagery comes from Planetary Computer and NASA GIBS through
the imagery library in [`eodata_fetchers/`](eodata_fetchers); no credentials are needed.

```bash
git clone https://github.com/insait-institute/GeoSeek-interface.git && cd GeoSeek-interface
make setup      # .venv with requirements.txt, npm packages; creates config.toml
```

Set the cache folders before the first run: see [Imagery](#imagery).

## Web interface

```bash
make dev        # open http://127.0.0.1:5173
```

1. **Open a case.** The map shows the start point and the day; there is no basemap.
2. **Request imagery.** Draw an area on the map, pick a day on the timeline, tick one or more sensors and press
   *request*. The timeline marks the days on which each sensor has a scene over the area. Pictures appear on the map at
   their true footprint.
3. **Answer.** Choose the cause type, place a pin on the cause, and give a day or a window of days. The interface then
   shows the cause and the scores.

Answers are appended to `votes/<name>.jsonl` and every action of a search to `logs/`. To serve the interface to
others, run `make build` and then `make backend`.

After the verdict a case can be played again with *retry this case*, and the interface keeps each player's best
attempt per case. Both are there for fun and were not used in the paper's evaluation, where each case is solved once.

## Model harness

A model plays a case in a loop: each reply may call tools, and their results, with the pictures, return in the next
message, until it answers.

| tool | what it does | cost |
|---|---|---|
| `list_days` | the days with imagery over an area, per sensor, between two days, with cloud cover where available | free |
| `fetch_image` | one picture of one sensor, one area and one day, at most 1,000 pixels on a side | one picture, if one comes back |
| `view_map` | the pictures already received for one day, drawn together at their true footprints over any area | free |
| `answer` | the cause type, one point, and one day or a window of days | ends the case |

An area is a rectangle given by its centre, width and height, from 2 m to 4,000 km on a side. A model may receive as
many pictures as fit in its context window, at most 500.

Start the backend, then run a model through any OpenAI-compatible chat API (vLLM, LMDeploy, a provider's endpoint):

```bash
api/run_backend.sh 8100
PYTHONPATH=api .venv/bin/python -m geoseek_agent.run \
    --model <model> --base-url <chat API URL> --context <context window in tokens>
```

Every call of a reply is run in order. A case ends when the model answers, when its budget or its context is used up
and it does not answer when asked once, or after 2,000 tool calls. Replies are capped at 16,384 tokens and 16 tool
calls. Cases that already have an answer are skipped, so an interrupted run can be started again. For a model without
a tool-calling format, `--text-tools` describes the tools in the system prompt and takes one call per reply.

To write your own loop, use `geoseek_agent` directly:

```python
from geoseek_agent import Episode, HttpBackend, openai_tools

ep = Episode(HttpBackend("http://127.0.0.1:8100"), case="<event_id>", name="<model name>", budget=500)
ep.start()
system, brief = ep.system_prompt(), ep.brief_text()    # the system prompt and the first user message
result = ep.call(tool_name, tool_args)                 # result.text, result.images (PNG), result.done
ep.no_answer()                                         # closes a case the model did not answer
```

`openai_tools()` and `anthropic_tools()` give the tool definitions in either format. Answers are appended to
`api/runs/votes/<model name>.jsonl` and every action to `api/runs/sessions/`.

## Imagery

Pictures are fetched on demand by the library in [`eodata_fetchers/`](eodata_fetchers), from public archives that need
no credentials:

| sensor | archive | product |
|---|---|---|
| Sentinel-2 | Planetary Computer | Level-2A |
| Landsat 8/9 | Planetary Computer | Collection 2 Level-2 |
| Sentinel-1 | Planetary Computer | RTC; GRD where no RTC exists (open ocean, polar) |
| MODIS, VIIRS | NASA GIBS | daily true-colour tiles |

**Cache.** Everything fetched is kept on disk and read from there afterwards. Two folders, set in `config.toml` (and in
`api/config.agent.toml` for the model harness): `cache_dir` for the served pictures and `[fetcher] eodata_cache` for
catalogue answers and downloaded pixels. The cache grows with every new area and day, so give it a disk with room.

**One backend.** Nothing else to set: the backend fetches in its own process and keeps the archives' rate limits
itself.

**Several backends.** Each backend keeps its own rate limits, so together they can exceed what the archives allow. Run
one fetch server and point every backend at it; the server makes all requests under one set of limits and one cache:

```bash
EODATA_CACHE=/data/eodata .venv/bin/python -m eodata_fetchers.core.server --port 8765 --workers 16
export EODATA_SERVER=<host>:8765      # in the environment of every backend
```

- The server writes its address and an access token to `~/.config/eodata_fetchers/`. A backend on another machine
  needs the token: copy the file and set `EODATA_SERVER_TOKEN_FILE`, or set `EODATA_SERVER_TOKEN`.
- `--processes` runs each call in its own worker process instead of a thread.
- Without a server, backends can still share downloaded pixels: give each its own `eodata_cache` and the same
  `[fetcher] eodata_shared_blob_root`.

## Scoring

```bash
PYTHONPATH=api .venv/bin/python -m geoseek_agent.scoring \
    --solver <name>=api/runs/votes/<name>.jsonl --out scores/
```

- **Cause score**: +1 for the right cause type, 0 for *cannot tell*, −1 for a wrong type. Effects with a single cause
  type are left out.
- **vIoP**: the share of the answered days on which the day lies in the cause's window and the point lies on the
  cause's footprint of that day. It is 0 when the cause type is wrong.
- **Goal progress**: the share of the distance from the start to the cause that the answer covers, in space and time.
  It is 1 on the cause, 0 at the start, and 0 when the cause type is wrong.

All scores are averaged over the cases of each cause type, then over cause types, then over effects.

## Data

| file | content |
|---|---|
| `data/test.jsonl.gz` | the 1,019 test pairs, all reviewed |
| `data/train.jsonl.gz` | the 9,220 training pairs |
| `data/ui_start_points.jsonl` | the start point and start day of each case |
| `data/class_descriptions.json` | the 8 effects and 17 cause types, with their definitions |

The two splits are gzipped JSON Lines, one cause–effect pair per line; the interface, the harness and the scorer read
them as they are. A pair has these fields:

| field | type | content |
|---|---|---|
| `event_id` | string | the pair's identifier |
| `effect_class`, `cause_class` | string | the effect and the cause type, as named in `class_descriptions.json` |
| `title` | string | a one-line name of the event |
| `source_url` | string | the source record of the pair |
| `data_type` | string | the outcome of the review by two reviewers: `agreed` (both trace the cause), `disagreed` (one does), `unsure` (neither does) or `unreviewed` |
| `human_verification` | object or null | `cause_visible`: the sensors in which a reviewer marked the cause as visible; null when unreviewed |
| `nearest_test_km` | number | training pairs only: the distance from the cause to the nearest cause of the same class in the test set |
| `effect`, `cause` | object | the two sides of the pair (see below) |

Each side, `effect` and `cause`:

| field | type | content |
|---|---|---|
| `description_no_context` | string | a sentence without place or date; the effect's is what the solver is shown |
| `description` | string | the full description, with names and places |
| `anchor_place`, `anchor_context` | string or null | the place and its region or country |
| `time_start`, `time_end` | date | the side's window of days |
| `track` | list | the periods of the side, in order of time |

Each period of a `track`:

| field | type | content |
|---|---|---|
| `from`, `to` | date | the days of the period |
| `geometry` | GeoJSON Polygon or MultiPolygon | the footprint on those days, in longitude and latitude |
| `bbox` | object | `min_lat`, `max_lat`, `min_lon`, `max_lon`: the footprint of the few periods without a `geometry` |
| `lat`, `lon` | number | one recorded point of the period |

The search oracle of the paper covers 714 of the 728 agreed test pairs: those in which both reviewers marked the same
sensor and one of its reviewed pictures lies within seven days of the cause window.

Each line of `ui_start_points.jsonl` gives a pair's `event_id`, `start_lat`, `start_lon` and `start_day`.

Only the 861 earliest pairs of the reviewed pool are separated from the test set in time or by site; many of the other
training pairs lie at the sites or in the periods of test pairs, so filter them by `nearest_test_km` and by date before
training on them.

The interface serves the test set. To serve training pairs too, add `data/train.jsonl.gz` to `splits` in the config.

## Tests

```bash
make test       # backend, harness and imagery library (no network)
make check      # lint, types, tests and browser specs
```

## License

The code is under the [MIT License](LICENSE). The data in `data/` is licensed per class, as listed in
[LICENSE-DATA.md](LICENSE-DATA.md).
