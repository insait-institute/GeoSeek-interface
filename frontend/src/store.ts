import { create } from "zustand";
import { SENSORS } from "./sensors";
import { BOX_SENSORS } from "./ticks";
import { api, MODALITIES, addDays, dayLabel, type Answer, type AppConfig, type Availability, type Brief, type PairStats, type Modality, type RecordList, type RequestRow, type Reveal, type Score, type Filters, emptyAnswer, normAnswer, daysBetween } from "./api";

export interface Overlay {
  id: string; modality: Modality; day: string; image_url: string; corners: number[][]; opacity: number;
  label: string; kind: "request"; z: number; loaded: boolean;   // loaded: the browser has the pixels
}
export type AOI = { lat: number; lon: number; radius_m: number; half_e_m?: number; half_n_m?: number };
export interface Inflight { id: number; modality: Modality; day: string; started: number; aoi: AOI }
/** The same request box: centre, size and rectangle all equal. */
export const sameBox = (r: AOI, a: AOI) => r.lat === a.lat && r.lon === a.lon && r.radius_m === a.radius_m && (r.half_e_m ?? r.radius_m) === (a.half_e_m ?? a.radius_m) && (r.half_n_m ?? r.radius_m) === (a.half_n_m ?? a.radius_m);
export type Mode = "none" | "pin";

interface State {
  config: AppConfig | null;
  session_id: string;
  view: "pick" | "play";
  filters: Filters;
  list: RecordList | null;
  eventId: string | null;
  brief: Brief | null;
  requests: RequestRow[];
  overlays: Overlay[];
  selected: Record<Modality, boolean>;   // ticked sensors: requested on "request", and shown on the map
  day: string;
  range: { from: string; to: string };   // the timeline VIEW: a window of fixed width that pans to follow the day and zooms around it
  lookup: { from: string; to: string };  // the catalogue window the scene listing covers: only ever grows (stepping past it extends it)
  panRange: (dir: -1 | 1) => void;        // slide the view by half its width without changing the day
  extendLookup: (dir: -1 | 1) => void;    // ask the catalogue further back / forward (for scene stepping beyond what is known)
  extendLookupTo: (from: string, to: string) => void;
  // the request area: centre + half-side (the model's square); a drawn rectangle adds its half-width (E-W) and half-height (N-S)
  aoi: AOI | null;
  mode: Mode;
  pin: { lat: number; lon: number } | null;
  answer: Answer;
  dayPinned: boolean;            // the player set an answer window; otherwise the window is the day shown on the map
  setWindow: (from: string, to: string) => void;   // the answer time window (from the timeline or the panel), logged
  availability: Availability | null;   // catalogue scenes per day over the current square, beyond the record listing
  refreshAvailability: () => void;
  reveal: Reveal | null;
  score: Score | null;
  busy: number;
  error: string | null;
  focusOverlay: string | null;
  inflight: Inflight[];          // live requests waiting on the fetcher
  pairStats: PairStats | null;   // human benchmark for the open pair (after reveal)
  attempt: number;               // attempt number of the open pair in this session (1 = first, counted globally)
  counted: boolean;              // the last verdict counted in the global benchmark (first attempt)
  personalBest: boolean;         // the last verdict became this person's best on the case
  retry: () => Promise<void>;
  showInfo: boolean;
  setShowInfo: (v: boolean) => void;
  showGuide: boolean;            // the search guide window, opened by the (i) button
  setShowGuide: (v: boolean) => void;
  showWelcome: boolean;
  setShowWelcome: (v: boolean) => void;
  markLoaded: (id: string) => void;

  init: () => Promise<void>;
  _doInit: () => Promise<void>;
  newSession: () => Promise<void>;
  importLog: (text: string) => Promise<string>;
  name: string | null;           // the reviewer's name: optional, labels the votes file, lets the session be found again
  setName: (name: string) => Promise<void>;
  resumeByName: (name: string) => Promise<string>;
  setFilters: (f: Partial<Filters>) => void;
  loadList: () => Promise<void>;
  openPair: (eid: string, retry?: boolean) => Promise<void>;
  openRandom: (only?: Partial<Filters>) => Promise<void>;
  backToList: () => void;
  setDay: (d: string, log?: boolean) => void;
  setRange: (from: string, to: string) => void;   // the timeline span (zoom / pan), clamped to the game's dates
  toggleSelected: (m: Modality) => void;
  setAoi: (a: State["aoi"]) => void;
  setMode: (m: Mode) => void;
  setPin: (p: State["pin"]) => void;
  setAnswer: (a: Partial<Answer>) => void;
  unpinDay: () => void;
  bringToFront: (id: string) => void;
  bringModalityToFront: (m: Modality) => void;
  logView: (v: { lat: number; lon: number; zoom: number; bounds: number[] }) => void;
  dayStatus: (m: Modality, day: string) => "fetched" | "no scene" | "not yet in orbit" | "scene" | "unknown";
  request: () => Promise<void>;
  submitAnswer: () => Promise<void>;
  doReveal: () => Promise<void>;
  skip: () => Promise<void>;
  next: (sameClass?: boolean) => Promise<void>;
}

const noneTicked = () => Object.fromEntries(MODALITIES.map((m) => [m, false])) as Record<Modality, boolean>;
const SESSION_KEY = "geoseek_session";
// The catalogue is asked for at most this many days each side of the day shown. Zooming the timeline out to decades
// must not turn into a decades-long scene search over three catalogues; stepping "scene" past the window extends it.
const LOOKUP_DAYS = 400;
const clampToDay = (from: string, to: string, d: string): [string, string] | null => {
  const a = from > addDays(d, -LOOKUP_DAYS) ? from : addDays(d, -LOOKUP_DAYS), b = to < addDays(d, LOOKUP_DAYS) ? to : addDays(d, LOOKUP_DAYS);
  return a <= b ? [a, b] : null;
};
let zCounter = 1;
let setTimeTimer: number | undefined;
let windowTimer: number | undefined;
let navSeq = 0;   // bumped on every navigation: a case load that finishes after the player moved on is dropped
// one init per PAGE, kept on window so hot-reloaded copies of this module (dev server) never start a second session
const pageInit = window as unknown as { __geoseekInit?: Promise<void> | null };
let sessionReset: Promise<void> | null = null;   // in-flight recovery, so a burst of 404s makes one session
async function doInit(set: (p: Partial<State>) => void, get: () => State): Promise<void> {
  await get()._doInit();
  void set;
}
let availTimer: number | undefined;
let requestWaiting = false;   // a request is waiting for the new box's catalogue answer: a second Enter meanwhile is ignored
let guideOpenedAt = 0;   // when the search guide was opened, for the time it stayed open
let squareTimer: number | undefined;
let viewTimer: number | undefined;
let rangeTimer: number | undefined;
let jobCounter = 0;
// the catalogue is asked per sensor group, and only for the days it has not answered yet: zooming out or sliding
// the view asks for the new edge only (a Sentinel-2 search over a whole year can take 20 s), never the whole span again
const AVAIL_GROUPS = ["modis,viirs", "sentinel2_rgb", "landsat_rgb", "sentinel1_sar"];
// an empty answer for one of these reasons may not repeat: the same request may be sent again
const TRANSIENT = /timed out|timeout|TransientNetwork|RateLimited|circuit open|worker/i;
let availKnown: Record<string, { key: string; from: string; to: string }> = {};   // per group: the days already answered
const availGroup = (m: string) => AVAIL_GROUPS.find((g) => g.split(",").includes(m)) ?? m;
/** Decode the image in the browser before it is counted as loaded; the map fetches the same URL from cache. */
function preload(url: string, done: () => void) {
  const img = new Image();
  img.onload = done; img.onerror = done;
  img.src = url;
}

function overlayFromResult(row: RequestRow, idx: number): Overlay | null {
  const r = row.result;
  if (r.status !== "ok" || !r.image_url || !r.corners) return null;
  return { id: `req-${idx}-${r.image_url.split("/").pop()}`, modality: row.modality, day: r.day ?? row.time, image_url: r.image_url,
    corners: r.corners, opacity: 1, label: `${SENSORS[row.modality].name} ${r.day}`, kind: "request", z: zCounter++, loaded: false };
}

export const useStore = create<State>((set, get) => ({
  config: null, session_id: "", view: "pick", name: null,
  filters: { effect_class: "", cause_class: "", played: "" },
  list: null, eventId: null, brief: null, requests: [], overlays: [], selected: noneTicked(),
  day: "", range: { from: "", to: "" }, lookup: { from: "", to: "" }, aoi: null, mode: "none", pin: null, answer: emptyAnswer(), dayPinned: false, availability: null, inflight: [], pairStats: null, showInfo: false, showGuide: false, showWelcome: false, attempt: 1, counted: true, personalBest: false,
  reveal: null, score: null, busy: 0, error: null, focusOverlay: null,

  init: () => {
    // runs once even when React mounts twice (StrictMode) or two tabs race: one session per browser, never two
    if (!pageInit.__geoseekInit) pageInit.__geoseekInit = doInit(set, get).catch((e) => { pageInit.__geoseekInit = null; set({ error: String(e) }); });
    return pageInit.__geoseekInit;
  },
  _doInit: async () => {
    // a 404 "no such session" from any call: start ONE fresh session instead of showing errors over stale numbers.
    // The guard lives on window, so hot-reloaded copies of this module (dev server) never add a second listener.
    const w = window as unknown as { __geoseekSessionGone?: boolean; __geoseekVisibility?: boolean };
    if (!w.__geoseekVisibility) {   // tab hidden / shown: separates thinking time from time away
      w.__geoseekVisibility = true;
      document.addEventListener("visibilitychange", () => {
        const { eventId, session_id, view } = get();
        if (eventId && session_id && view === "play") void api.log(session_id, eventId, "visibility", { state: document.visibilityState });
      });
    }
    if (!w.__geoseekSessionGone) {
      w.__geoseekSessionGone = true;
      window.addEventListener("geoseek-session-gone", () => {
        if (sessionReset) return;
        sessionReset = get().newSession().then(() => set({
          error: "your previous session no longer exists on the server (its data was reset), so a new one was started — type your name again to continue",
        })).finally(() => { sessionReset = null; });
      });
    }
    const config = await api.config();
    let sid = localStorage.getItem(SESSION_KEY) ?? "";
    let st = null;
    if (sid) {
      try { st = await api.session(sid); }
      catch (e) {
        if (/^Error: 404/.test(String(e))) sid = "";     // the session really is gone: start a new one
        else { set({ error: "could not reach the server to resume your session; retrying on next load" }); }  // keep the id
      }
    }
    if (!sid) { sid = (await api.newSession()).session_id; localStorage.setItem(SESSION_KEY, sid); }
    let welcomed = true;
    try { welcomed = localStorage.getItem("geoseek_welcomed") === "1"; } catch { /* private mode: show it */ }
    set({ config, session_id: sid, name: st?.name ?? null, showWelcome: !welcomed });
    const hash = location.hash.replace(/^#\/?/, "");
    if (hash.startsWith("play/")) await get().openPair(decodeURIComponent(hash.slice(5)));
    else if (st?.current) await get().openPair(st.current.event_id);
    else await get().loadList();
  },
  newSession: async () => {
    navSeq++;
    const sid = (await api.newSession()).session_id;
    localStorage.setItem(SESSION_KEY, sid);
    set({ session_id: sid, name: null, view: "pick", brief: null, eventId: null });
    location.hash = "";
    await get().loadList();
  },
  setName: async (name) => {
    const r = await api.setName(get().session_id, name);
    set({ name: r.name });
  },
  resumeByName: async (name) => {
    const st = await api.byName(name);
    localStorage.setItem(SESSION_KEY, st.session_id);
    set({ session_id: st.session_id, name: st.name, view: "pick", brief: null, eventId: null, list: null, error: null });
    location.hash = "";
    await get().loadList();
    return `welcome back, ${st.name}: ${Object.keys(st.played).length} cases played`;
  },
  importLog: async (text) => {
    const r = await api.importSession(text);
    localStorage.setItem(SESSION_KEY, r.session_id);
    set({ session_id: r.session_id, name: r.state.name, view: "pick", brief: null, eventId: null, list: null, error: null });
    location.hash = "";
    await get().loadList();
    return `${r.lines} actions loaded; ${Object.keys(r.state.played).length} pairs played`;
  },
  setFilters: (f) => { set({ filters: { ...get().filters, ...f } }); void get().loadList(); },
  loadList: async () => { set({ list: await api.records(get().filters, get().session_id) }); },

  openPair: async (eid, retry = false) => {
    if (!get().name) { set({ view: "pick", error: "type your name first — every result is saved under it" }); location.hash = ""; return; }
    const my = ++navSeq;
    set((s) => ({ busy: s.busy + 1, error: null }));
    try {
      const brief = await api.pair(eid, get().session_id, retry);
      if (my !== navSeq) return;   // the player went back to the list (or elsewhere) while this case was loading
      const requests = brief.requests;
      const overlays = requests.map(overlayFromResult).filter((o): o is Overlay => !!o);
      const e = brief.effect;
      const aoi = { lat: +e.anchor.lat.toFixed(4), lon: +e.anchor.lon.toFixed(4), radius_m: 10_000 };   // on the anchor, 20 km square
      const answer = brief.reveal ? normAnswer(brief.last_answer)
                                  : (brief.answer ? normAnswer(brief.answer) : { ...emptyAnswer(), day_from: e.day, day_to: e.day });
      eid = brief.code;   // the player only ever sees the case code; the server accepts both
      // zero state: every case starts with nothing ticked, the 20 km area on the effect point, the effect day and an
      // empty answer, whatever the previous case left behind. Only an attempt being resumed (or a locked case) brings
      // back its own pictures, with their sensors ticked. open_state below records exactly what the player started from.
      const selected = noneTicked();
      for (const o of overlays) selected[o.modality] = true;
      set({ view: "play", eventId: eid, brief, requests, overlays, selected, day: e.day, range: { ...brief.scrubber }, lookup: { ...brief.scrubber }, aoi, pin: answer.pin ?? null,
        mode: "none", answer, dayPinned: !!(brief.answer?.day_from ?? brief.answer?.day),
        reveal: brief.reveal ?? null, score: brief.last_score ?? null,
        focusOverlay: null, availability: null, pairStats: null, inflight: [],
        attempt: brief.attempt || 1, counted: (brief.attempt || 1) === 1 });
      for (const o of overlays) preload(o.image_url, () => get().markLoaded(o.id));
      location.hash = `#/play/${encodeURIComponent(eid)}`;
      get().refreshAvailability();
      // the starting state of the episode, which no later line implies: what is ticked, the seeded area, the day,
      // the screen size, and the UI build
      void api.log(get().session_id, eid, "open_state", {
        selected: MODALITIES.filter((m) => selected[m]), aoi, day: e.day, answer,
        viewport: { w: window.innerWidth, h: window.innerHeight, dpr: window.devicePixelRatio }, app_version: __APP_VERSION__,
      });
    } catch (err) { set({ error: String(err) }); }
    finally { set((s) => ({ busy: s.busy - 1 })); }
  },
  openRandom: async (only) => {
    try {
      const { code, tier, opened_by_others } = await api.random({ ...get().filters, ...(only ?? {}) }, get().session_id);
      await get().openPair(code);
      const why = tier === "unsolved" ? "every case has been tried by someone: this one is still unsolved"
        : tier === "solved" ? "every case has been tried and solved by someone: this one is solved already, play it if you like" : "";
      const busy = opened_by_others ? "another player has this case open right now (every other one is taken too)" : "";
      if (why || busy) set({ error: [why, busy].filter(Boolean).join(" · ") });
    } catch (err) {
      const s = String(err);
      set({ error: /^Error: 404/.test(s) ? (only?.effect_class ? `nothing left in ${only.effect_class.replace(/_/g, " ")}: you gave a verdict on every case of this class — use next (any class)` : "nothing left to play: you gave a verdict on every case matching your filters — change the filters") : s });
    }
  },
  backToList: () => { navSeq++; set({ view: "pick" }); location.hash = ""; void get().loadList(); },

  setDay: (d, log = true) => {
    const { brief, eventId, session_id } = get();
    if (!brief) return;
    const first = "2000-02-24", today = new Date().toISOString().slice(0, 10);   // the earliest satellite date in the game, and now
    if (d < first) d = first; if (d > today) d = today;
    let { from, to } = get().range;
    if (d < from || d > to) {   // the day left the view: pan the view (same width) so the day sits in its middle
      const span = Math.max(6, daysBetween(from, to));
      from = addDays(d, -Math.round(span / 2)); to = addDays(from, span);
      if (from < first) { from = first; to = addDays(first, span); }
      if (to > today) { to = today; from = addDays(today, -span); }
    }
    set({ day: d, range: { from, to }, ...(get().dayPinned ? {} : { answer: { ...get().answer, day_from: d, day_to: d } }) });
    const lk = get().lookup;
    if (lk.from && (d < lk.from || d > lk.to)) {   // the day jumped out of the known window: a fresh window around it, not a union spanning the jump
      const nf = addDays(d, -LOOKUP_DAYS) < first ? first : addDays(d, -LOOKUP_DAYS), nt = addDays(d, LOOKUP_DAYS) > today ? today : addDays(d, LOOKUP_DAYS);
      set({ lookup: { from: nf, to: nt } }); get().refreshAvailability();
    } else { const c = clampToDay(from, to, d); if (c) get().extendLookupTo(c[0], c[1]); }
    if (log) { window.clearTimeout(setTimeTimer); setTimeTimer = window.setTimeout(() => api.log(session_id, eventId, "set_time", { time: d }), 400); }
  },
  toggleSelected: (m) => {
    const selected = !get().selected[m];
    set({ selected: { ...get().selected, [m]: selected } });
    if (get().eventId) void api.log(get().session_id, get().eventId, "select_modality", { modality: m, selected });
  },
  setAoi: (aoi) => {
    const prev = get().aoi;
    // another box: the catalogue answer of the old box no longer applies. Dropped at once (not when the new lookup
    // starts half a second later), so no tick, status or request is ever judged against the previous box.
    const moved = !prev || !aoi || prev.lat !== aoi.lat || prev.lon !== aoi.lon || prev.radius_m !== aoi.radius_m;
    if (moved) { availKnown = {}; set({ aoi, availability: null }); } else set({ aoi });
    get().refreshAvailability();
    window.clearTimeout(squareTimer);
    if (aoi && get().eventId) squareTimer = window.setTimeout(() => api.log(get().session_id, get().eventId, "set_square", aoi), 600);
  },
  setRange: (from, to) => {
    const first = "2000-02-24", today = new Date().toISOString().slice(0, 10);
    if (from < first) from = first; if (to > today) to = today;
    if (daysBetween(from, to) < 6) to = addDays(from, 6);
    set({ range: { from, to } });
    const c = clampToDay(from, to, get().day);   // the view may show decades; the catalogue is asked only around the day shown
    if (c) get().extendLookupTo(c[0], c[1]);
    window.clearTimeout(rangeTimer);   // the timeline view after a zoom / pan settles: what span the player was looking at
    if (get().eventId) rangeTimer = window.setTimeout(() => api.log(get().session_id, get().eventId, "set_range", { from, to }), 400);
  },
  panRange: (dir) => {
    const { from, to } = get().range;
    const step = Math.max(3, Math.round(daysBetween(from, to) / 2)) * dir;
    get().setRange(addDays(from, step), addDays(to, step));
  },
  /** Grow the catalogue window to cover [from, to]; a new listing is fetched only when it actually grew. */
  extendLookupTo: (from, to) => {
    const lk = get().lookup;
    const nf = !lk.from || from < lk.from ? from : lk.from, nt = !lk.to || to > lk.to ? to : lk.to;
    if (nf !== lk.from || nt !== lk.to) { set({ lookup: { from: nf, to: nt } }); get().refreshAvailability(); }
  },
  extendLookup: (dir) => {
    const { from, to } = get().lookup;
    const first = "2000-02-24", today = new Date().toISOString().slice(0, 10);
    const by = Math.min(LOOKUP_DAYS, Math.max(90, daysBetween(get().range.from, get().range.to)));
    if (dir < 0) get().extendLookupTo(addDays(from, -by) < first ? first : addDays(from, -by), to);
    else get().extendLookupTo(from, addDays(to, by) > today ? today : addDays(to, by));
  },
  refreshAvailability: () => {
    window.clearTimeout(availTimer);
    availTimer = window.setTimeout(async () => {
      const { aoi, brief, eventId, session_id, reveal, lookup } = get();
      if (!aoi || !brief || !eventId) return;
      const start = reveal && reveal.cause.time_start < lookup.from ? reveal.cause.time_start : lookup.from;
      const end = reveal && reveal.cause.time_end > lookup.to ? reveal.cause.time_end : lookup.to;
      // one call per catalogue group, so each sensor's ticks and status land as soon as its search answers
      const key = `${eventId}|${aoi.lat}|${aoi.lon}|${aoi.radius_m}`;
      if (!get().availability || Object.values(availKnown).some((k) => k.key !== key)) { availKnown = {}; set({ availability: null }); }
      await Promise.all(AVAIL_GROUPS.map(async (g) => {
        const k = availKnown[g];
        const fresh = !k || k.key !== key || end < addDays(k.from, -1) || start > addDays(k.to, 1);
        const segs: [string, string][] = fresh ? [[start, end]]
          : [...(start < k.from ? [[start, addDays(k.from, -1)] as [string, string]] : []), ...(end > k.to ? [[addDays(k.to, 1), end] as [string, string]] : [])];
        if (!segs.length) return;
        try {
          const parts = await Promise.all(segs.map(([a, b]) => api.availability(eventId, session_id, aoi, a, b, g)));
          const now = get();
          if (now.eventId !== eventId || !now.aoi || `${now.eventId}|${now.aoi.lat}|${now.aoi.lon}|${now.aoi.radius_m}` !== key) return;
          const cur = { ...(now.availability ?? {}) } as Availability;
          for (const part of parts) for (const [m, days] of Object.entries(part) as [Modality, Availability[Modality]][]) cur[m] = fresh ? { ...days } : { ...(cur[m] ?? {}), ...days };
          // a sensor left out of the answer (its catalogue search failed) stays "unknown" and is asked again next time
          if (g.split(",").every((m) => parts.every((part) => m in part))) {
            const kk = availKnown[g];
            availKnown[g] = fresh || !kk || kk.key !== key ? { key, from: start, to: end } : { key, from: start < kk.from ? start : kk.from, to: end > kk.to ? end : kk.to };
          }
          set({ availability: cur });
        } catch { /* availability is a convenience; the status says "not listed" without it */ }
      }));
    }, 500);
  },
  setMode: (mode) => set({ mode }),
  setPin: (pin) => {
    set({ pin, answer: { ...get().answer, pin } });
    if (pin && get().eventId) void api.log(get().session_id, get().eventId, "place_pin", pin);
  },
  setAnswer: (a) => {
    if ("cause_class" in a && a.cause_class !== get().answer.cause_class && get().eventId)
      void api.log(get().session_id, get().eventId, "select_cause", { cause_class: a.cause_class });   // every choice, not only the confirmed one
    set({ answer: { ...get().answer, ...a }, ...("day_from" in a || "day_to" in a ? { dayPinned: (a.day_from ?? get().answer.day_from) != null } : {}) });
  },
  setWindow: (a, b) => {
    const [day_from, day_to] = a <= b ? [a, b] : [b, a];
    set({ answer: { ...get().answer, day_from, day_to }, dayPinned: true });
    window.clearTimeout(windowTimer);
    if (get().eventId) windowTimer = window.setTimeout(() => api.log(get().session_id, get().eventId, "set_window", { day_from, day_to }), 400);
  },
  unpinDay: () => set({ dayPinned: false, answer: { ...get().answer, day_from: get().day, day_to: get().day } }),
  setShowGuide: (showGuide) => {
    const { eventId, session_id, view } = get();
    if (showGuide === get().showGuide) return;
    if (eventId && view === "play") void api.log(session_id, eventId, "show_guide", showGuide ? { open: true } : { open: false, ms: Date.now() - guideOpenedAt });
    if (showGuide) guideOpenedAt = Date.now();
    set({ showGuide });
  },
  setShowInfo: (showInfo) => {
    if (showInfo && !get().showInfo && get().eventId && get().view === "play") void api.log(get().session_id, get().eventId, "show_help", {});
    set({ showInfo });
  },
  setShowWelcome: (showWelcome) => set({ showWelcome }),
  markLoaded: (id) => set({ overlays: get().overlays.map((o) => (o.id === id ? { ...o, loaded: true } : o)) }),
  bringToFront: (id) => {
    set({ overlays: get().overlays.map((o) => (o.id === id ? { ...o, z: zCounter++ } : o)), focusOverlay: id });
    const o = get().overlays.find((x) => x.id === id);
    if (o && get().eventId) void api.log(get().session_id, get().eventId, "bring_to_front", { modality: o.modality, day: o.day, image_url: o.image_url });
  },
  logView: (v) => {   // the map viewport after a pan/zoom, debounced: where the player was looking
    window.clearTimeout(viewTimer);
    if (get().eventId) viewTimer = window.setTimeout(() => api.log(get().session_id, get().eventId, "set_view", v), 500);
  },
  bringModalityToFront: (m) => {
    const ovs = [...get().overlays].sort((a, b) => a.z - b.z).map((o) => (o.modality === m ? { ...o, z: zCounter++ } : o));
    const top = ovs.filter((o) => o.modality === m && o.day === get().day).pop();
    set({ overlays: ovs, focusOverlay: top?.id ?? get().focusOverlay });
    if (get().eventId) void api.log(get().session_id, get().eventId, "bring_to_front", { modality: m, day: get().day, image_url: top?.image_url ?? null });
  },

  /** What a request of this sensor on this day would get, from what is known without asking: "fetched", "no scene",
   * "not yet in orbit", "scene", or "unknown" (no catalogue answer yet). Shared by the bar and by request(). */
  dayStatus: (m, d) => {
    const { config, brief, reveal, availability, requests, aoi } = get();
    if (!config || !brief) return "unknown";
    // fetched only with the current box: a picture from another box says nothing about this one (half-green tick)
    if (aoi && requests.some((r) => r.result.status === "ok" && r.modality === m && (r.result.day ?? r.time) === d && sameBox(r, aoi))) return "fetched";
    if (d < config.cutoffs[m]) return "not yet in orbit";
    const info = BOX_SENSORS.includes(m) ? undefined : brief.effect.days[m]?.[d] ?? reveal?.cause.days[m]?.[d];
    if (info) return info.n_scenes === 0 && !info.fetchable ? "no scene" : "scene";
    if (!availability || !(m in availability)) return "unknown";   // this sensor's catalogue has not answered yet
    const k = availKnown[availGroup(m)];
    if (!k || d < k.from || d > k.to) return "unknown";   // this day's part of the catalogue has not answered yet
    const live = availability[m]?.[d];
    return !live || live.n_scenes === 0 ? "no scene" : "scene";
  },
  request: async () => {
    if (requestWaiting) return;
    // the box (or day) just changed and the catalogue has not answered for it yet: wait for that answer (up to 15 s),
    // so only what exists over this box is asked. If it never comes (a failed search), the request goes as before.
    const unknownStrip = () => { const s = get(); return MODALITIES.some((m) => s.selected[m] && BOX_SENSORS.includes(m) && s.dayStatus(m, s.day) === "unknown"); };
    if (get().aoi && get().eventId && unknownStrip()) {
      requestWaiting = true;
      set({ error: "checking which days have pictures over this box…" });
      get().refreshAvailability();
      const t0 = Date.now();
      try { while (unknownStrip() && Date.now() - t0 < 15_000) await new Promise((r) => window.setTimeout(r, 200)); }
      finally { requestWaiting = false; }
      if (get().error === "checking which days have pictures over this box…") set({ error: null });
    }
    const { aoi, day, selected, eventId, session_id, reveal, requests: done } = get();
    if (!aoi || !eventId) return;
    const review = !!reveal;   // after the verdict: fetch to review the case; shown the same way, never counted
    const ticked = MODALITIES.filter((m) => selected[m]);
    const dayText = dayLabel(day, get().brief?.effect.day ?? "", !!reveal);
    if (!ticked.length) { set({ error: "tick at least one sensor in the bar below (keys 1–5), then request" }); return; }
    // a sensor known to have no scene that day (or not yet in orbit) is not asked: it would cost nothing but tells nothing
    const skipped = ticked.filter((m) => ["no scene", "not yet in orbit"].includes(get().dayStatus(m, day)));
    const logSkip = (mods: Modality[], reason: string) => { if (mods.length) void api.log(session_id, eventId, "request_skipped", { modalities: mods, time: day, reason, aoi }); };
    if (skipped.length === ticked.length) { logSkip(skipped, "no scene"); set({ error: `${skipped.map((m) => SENSORS[m].short).join(", ")}: no scene over this box on ${dayText} — pick another day, sensor or box (nothing was requested)` }); return; }
    if (aoi.radius_m > 2_000_000) { set({ error: `area too large (${Math.round(aoi.radius_m / 500)} km across): the biggest request is 4000 km across — draw a smaller one` }); return; }
    // only what is missing: a picture already fetched (or being fetched) for this sensor, area and day is not asked for again
    const same = (r: AOI) => sameBox(r, aoi);
    const have = (m: Modality) => done.some((r) => r.result.status === "ok" && r.modality === m && r.time === day && same(r))
      || get().inflight.some((j) => j.modality === m && j.day === day && same(j.aoi));
    // the same sensor, box and day already came back empty (not for a passing reason like a timeout): asking again
    // would only bring the same answer
    const emptyBefore = (m: Modality) => done.some((r) => r.result.status !== "ok" && r.modality === m && r.time === day && same(r) && !TRANSIENT.test(r.result.reason ?? ""));
    const repeat = ticked.filter((m) => !skipped.includes(m) && !have(m) && emptyBefore(m));
    const mods = ticked.filter((m) => !have(m) && !skipped.includes(m) && !repeat.includes(m));
    logSkip(skipped, "no scene");
    logSkip(ticked.filter((m) => have(m) && !skipped.includes(m)), "already fetched");
    logSkip(repeat, "came back empty before");
    const notes = [
      ...(skipped.length ? [`${skipped.map((m) => SENSORS[m].short).join(", ")}: no scene over this box on ${dayText}`] : []),
      ...(repeat.length ? [`${repeat.map((m) => SENSORS[m].short).join(", ")}: already came back empty for this box on ${dayText} — try another day or move the box`] : []),
    ];
    if (!mods.length) { set({ error: notes.length ? `${notes.join("; ")} (nothing was requested)` : `the ticked sensors are already fetched (or on their way) for this square on ${dayText}: change the day, the square or the sensors` }); return; }
    // the notes about sensors not asked stay visible while the others are fetched
    set({ error: notes.length ? `${notes.join("; ")}, not requested` : null });
    const nav = navSeq;   // a picture that lands after the player moved to another case (or a retry) belongs to that old attempt: the server logged it there, the screen drops it
    // the sensors are fetched side by side, and the player may keep moving the day and asking for more meanwhile
    await Promise.all(mods.map(async (m) => {
      const job: Inflight = { id: ++jobCounter, modality: m, day, started: Date.now(), aoi: { ...aoi } };
      set({ inflight: [...get().inflight, job] });
      let res;
      try { res = await api.request(eventId, { session_id, modality: m, lat: aoi.lat, lon: aoi.lon, radius_m: aoi.radius_m, time: day, ...(aoi.half_e_m != null ? { half_e_m: aoi.half_e_m, half_n_m: aoi.half_n_m } : {}) }); }
      catch (err) { if (nav === navSeq) set({ error: `${m} ${dayText}: ${String(err).replace(/^Error: /, "")}` }); return; }
      finally { set({ inflight: get().inflight.filter((j) => j.id !== job.id) }); }
      if (nav !== navSeq || get().eventId !== eventId) return;
      const row: RequestRow = { modality: m, lat: aoi.lat, lon: aoi.lon, radius_m: aoi.radius_m, half_e_m: aoi.half_e_m, half_n_m: aoi.half_n_m, time: day, result: res, t: res.t, review };
      if (res.status === "no_data") set({ error: `${SENSORS[m].short} on ${dayText}: nothing came back — ${(res.reason ?? "no data").replace(/^[A-Za-z]+: /, "").slice(0, 140)} (logged, not counted)` });
      const requests = [...get().requests, row];
      const ov = overlayFromResult(row, requests.length - 1);
      if (ov) preload(ov.image_url, () => get().markLoaded(ov.id));
      // the player is still on the day asked for: show the picture on top, and if the frame served is from a
      // nearby day, move to that day. If they moved on meanwhile, the picture is only added: no jump back
      const here = get().day === day;
      set({ requests, overlays: ov ? [...get().overlays, ov] : get().overlays, ...(ov && here ? { focusOverlay: ov.id } : {}) });
      if (ov && here && ov.day !== day) get().setDay(ov.day, false);
    }));
  },
  submitAnswer: async () => {
    const { eventId, session_id, answer } = get();
    if (!eventId) return;
    await api.answer(eventId, { ...answer, session_id });
  },
  doReveal: async () => {
    const { eventId, session_id } = get();
    if (!eventId || get().inflight.length) return;   // every picture on its way belongs to this answer: wait for it
    set((s) => ({ busy: s.busy + 1, error: null }));
    try {
      await get().submitAnswer();
      const r = await api.reveal(eventId, session_id);
      const rg = get().range;
      set({ reveal: r.reveal, score: r.score, mode: "none", pairStats: r.stats, attempt: r.attempt, counted: r.counted, personalBest: r.personal_best,
        range: { from: r.reveal.cause.time_start < rg.from ? r.reveal.cause.time_start : rg.from, to: r.reveal.cause.time_end > rg.to ? r.reveal.cause.time_end : rg.to } });
      get().refreshAvailability();
    } catch (err) { set({ error: String(err) }); }
    finally { set((s) => ({ busy: s.busy - 1 })); }
  },
  skip: async () => { await get().next(); },   // next() skips the open pair exactly once
  next: async (sameClass = false) => {
    const { eventId, session_id, reveal, brief } = get();
    if (eventId && !reveal) await api.skip(eventId, session_id);
    // same priority either way (untried, then unsolved, then solved; not one you answered); sameClass keeps the
    // effect class (never the cause class: the cause of the case just seen is known after its verdict)
    await get().openRandom(sameClass && brief ? { effect_class: brief.effect_class } : undefined);
  },
  retry: async () => { const eid = get().eventId; if (eid) await get().openPair(eid, true); },
}));

export { addDays };
