export type Modality = "modis" | "viirs" | "sentinel2_rgb" | "sentinel1_sar" | "landsat_rgb";
export const MODALITIES: Modality[] = ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"];

export interface AppConfig {
  provider: string;
  mode: "local" | "server";
  modalities: Modality[];
  labels: Record<Modality, string>;
  native_gsd_m: Record<Modality, number>;
  cutoffs: Record<Modality, string>;
  max_px: number;
  basemap: { tiles: string; subdomains: string[]; attribution: string };
  scrubber_pad_days: number[];
}

export interface DayInfo { coverage: number; cloud: number | null; n_scenes: number; fetchable: boolean; in_window?: boolean; period?: number }
export interface Period {
  from: string; to: string; lat: number; lon: number;             // the anchor point: all a player sees before reveal
  footprint?: GeoJSON.Geometry; bounds?: [number, number, number, number];
}
export interface Side {
  description_no_context: string; time_start: string; time_end: string; track: Period[];
  days: Record<Modality, Record<string, DayInfo>>;
}
/** All a player is told about the effect before the verdict: one point, one day, the description, the days with scenes. */
export interface EffectBrief {
  description_no_context: string; day: string; anchor: { lat: number; lon: number };
  days: Record<Modality, Record<string, DayInfo>>;
}
export interface Option { slug: string; label: string; definition: string }
export interface Grid { crs: string; transform: number[]; width: number; height: number }
export interface RequestResult {
  status: "ok" | "no_data"; reason?: string; image_url?: string; corners?: number[][]; grid?: Grid; day?: string;
  modality?: Modality; source?: string; scene_ids?: string[]; cloud?: number | null; coverage?: number | null;
  gsd_m?: number; cached?: boolean; note?: string; requested_gsd_m: number; aoi: GeoJSON.Polygon; review?: boolean; counted?: boolean; n_requests?: number; area_km2?: number; pixels?: number;
}
/** One request. `review` = fetched after the verdict to look at the case: shown like any picture, never counted. */
export interface RequestRow { modality: Modality; lat: number; lon: number; radius_m: number; half_e_m?: number; half_n_m?: number; time: string; result: RequestResult; t: string; review?: boolean }
/** Requests that count toward the score: pictures received while solving (not after the verdict). */
export const nCounted = (rows: RequestRow[]): number => rows.filter((r) => !r.review && r.result.status === "ok").length;
/** The answer: one cause class, ONE point, and a time window day_from..day_to (inclusive; equal = one day). */
export interface Answer { cause_class: string | null; pin: { lat: number; lon: number } | null; day_from: string | null; day_to: string | null; day?: string | null; confidence?: number | null }
export const emptyAnswer = (): Answer => ({ cause_class: null, pin: null, day_from: null, day_to: null, confidence: null });
/** Old logs carry a single `day`: read it as a one-day window. */
export const normAnswer = (a: Partial<Answer> | null | undefined): Answer => {
  const from = a?.day_from ?? a?.day ?? null;
  return { cause_class: a?.cause_class ?? null, pin: a?.pin ?? null, day_from: from, day_to: a?.day_to ?? from, confidence: a?.confidence ?? null };
};
export const windowText = (a: Pick<Answer, "day_from" | "day_to"> | null | undefined): string =>
  !a?.day_from ? "" : !a.day_to || a.day_to === a.day_from ? a.day_from : `${a.day_from} → ${a.day_to}`;
export interface Reveal {
  event_id: string; title: string; source_url: string; cause_class: string; cause_class_raw: string;
  data_type?: string; human_verification: { cause_visible?: string[] } | null;
  cause: Side & { description: string; anchor_place: string | null; anchor_context: string | null };
  effect: { description: string; anchor_place: string | null; anchor_context: string | null; time_start: string; time_end: string; track: Period[] };
}
export interface Score { class_correct: boolean | null; pin_km: number | null; day_error_days: number | null; window_days?: number; cause_window_days?: number; window_excess_days?: number; n_requests: number; answered: boolean; area_km2?: number; pixels?: number }
/** A window may be this many days wider than the cause window and still count as solved. */
export const WINDOW_SLACK_DAYS = 7;
export const timeOk = (s: Score | null | undefined): boolean => !!s && s.day_error_days === 0 && (s.window_excess_days ?? 0) <= WINDOW_SLACK_DAYS;
/** "time ✓" / "3 d off" / "12 d too wide" / "no window" */
export const timeText = (s: Score | null | undefined): string =>
  !s || s.day_error_days == null ? "no window" : s.day_error_days > 0 ? `${s.day_error_days} d off` : (s.window_excess_days ?? 0) > 0 ? `${s.window_excess_days} d too wide` : "time ✓";
export interface Brief {
  code: string; effect_class: string; effect: EffectBrief; cause_options: Option[];
  scrubber: { from: string; to: string }; requests: RequestRow[]; answer: Answer | null; reveal?: Reveal;
  attempt: number; attempts_done: number; last_score?: Score | null; last_answer?: Answer | null;
  status?: CaseStatus;
}
/** What a player may know about a case before solving it (counts across all players, nothing about the answer). */
export interface CaseStatus { opened: boolean; attempted: boolean; solved: boolean; unsolved: boolean; tries: number }
export interface Attempt { n: number; opened_at: string; finished: "reveal" | "skip" | null; finished_at: string | null; score: Score | null; answer: Answer | null; requests: unknown[] }
export interface AttemptRow { code: string; attempt: number; best: boolean; opened_at: string; finished_at: string | null; outcome: "reveal" | "skip"; n_requests: number; class_correct: boolean | null; pin_km: number | null; day_error_days: number | null; answer: Answer | null; requests: unknown[] }
export type Availability = Record<Modality, Record<string, { n_scenes: number; cloud: number | null }>>;
export interface BestFirst { score: Score; reviewer: string | null; t: string | null; solved: boolean }
export interface PairStats { tries: number; solved: number; partly: number; guessed: number; ever_solved: boolean; min_requests: number | null; avg_requests_solved: number | null; avg_requests_per_try: number | null; mean_pin_km: number | null; mean_day_error: number | null; best: BestFirst | null }
export interface Overall { cases_tried: number; cases_solved: number; tries: number; solved: number; solve_rate: number | null; avg_requests_solved: number | null }
export interface RecordRow { code: string; effect_class: string; day: string; played: boolean; stats: PairStats | null; opened?: boolean }
export interface RecordList { rows: RecordRow[]; n_total: number; filters: { effect_classes: string[]; cause_classes: string[] } }
/** What a player can filter by. The review outcome of a case is never exposed: all cases are served. */
export interface Filters { effect_class: string; cause_class: string; played: string }
export interface BestAttempt { attempt: number; score: Score; answer: Answer | null; finished_at: string | null }
export interface SessionState { session_id: string; name: string | null; played: Record<string, { action: string; t: string; score: Score | null; answer: Answer | null; n_requests: number; attempts: number; ever_solved: boolean; best_requests: number | null; best: BestAttempt | null }>; attempts: Record<string, Attempt[]>; current: { event_id: string; requests: unknown[]; answer: Answer | null } | null }

/** Every call has a deadline so the UI can never wait forever: 30 s, or `timeoutMs` for live fetches. */
async function j<T>(input: string, init?: RequestInit, timeoutMs = 30_000): Promise<T> {
  const ctl = new AbortController();
  const timer = window.setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(input, { ...init, signal: ctl.signal, headers: { "content-type": "application/json", ...(init?.headers ?? {}) } });
    if (!r.ok) {
      const text = await r.text();
      // the browser remembers a session the server no longer has (logs reset, other machine): let the store recover
      if (r.status === 404 && /no such session/.test(text)) window.dispatchEvent(new CustomEvent("geoseek-session-gone"));
      throw new Error(`${r.status} ${text}`);
    }
    return (await r.json()) as T;
  } catch (e) {
    if ((e as Error).name === "AbortError") throw new Error(`no answer from the server within ${Math.round(timeoutMs / 1000)} s`);
    throw e;
  } finally { window.clearTimeout(timer); }
}
const q = (o: Record<string, string | number | undefined>) =>
  new URLSearchParams(Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== "").map(([k, v]) => [k, String(v)]))).toString();

export const api = {
  config: () => j<AppConfig>("/api/config"),
  records: (f: Filters, session_id: string) => j<RecordList>(`/api/records?${q({ ...f, session_id })}`),
  random: (f: Filters, session_id: string) => j<{ code: string; tier: "untried" | "unsolved" | "solved"; untried_left: number; unsolved_left: number; opened_by_others: boolean }>(`/api/records/random?${q({ ...f, session_id })}`),
  newSession: () => j<{ session_id: string }>("/api/session", { method: "POST" }),
  session: (sid: string) => j<SessionState>(`/api/session/${sid}`),
  importSession: (text: string) => j<{ session_id: string; lines: number; state: SessionState }>("/api/session/import", { method: "POST", body: text, headers: { "content-type": "application/x-ndjson" } }),
  log: (sid: string, event_id: string | null, action: string, args: unknown, result: unknown = null) =>
    j(`/api/session/${sid}/log`, { method: "POST", body: JSON.stringify({ event_id, action, args, result }) }),
  pair: (eid: string, sid: string, retry = false) => j<Brief>(`/api/pair/${eid}?${q({ session_id: sid, retry: retry ? 1 : undefined })}`),
  attempts: (sid: string) => j<{ attempts: AttemptRow[] }>(`/api/session/${sid}/attempts`),
  setName: (sid: string, name: string) => j<{ session_id: string; name: string }>(`/api/session/${sid}/name`, { method: "POST", body: JSON.stringify({ name }) }),
  byName: (name: string) => j<SessionState>(`/api/sessions/by-name?${q({ name })}`),
  bestByName: (name: string) => j<{ name: string; best: Record<string, BestAttempt & { solved: boolean; session_id: string }> }>(`/api/best?${q({ name })}`),
  request: (eid: string, body: { session_id: string; modality: Modality; lat: number; lon: number; radius_m: number; time: string; half_e_m?: number; half_n_m?: number }) =>
    j<RequestResult & { t: string; n_requests: number }>(`/api/pair/${eid}/request`, { method: "POST", body: JSON.stringify(body) }, 150_000),
  answer: (eid: string, body: Answer & { session_id: string }) => j(`/api/pair/${eid}/answer`, { method: "POST", body: JSON.stringify(body) }),
  stats: () => j<{ pairs: Record<string, PairStats>; overall: Overall }>("/api/stats"),
  reveal: (eid: string, sid: string) => j<{ score: Score; reveal: Reveal; stats: PairStats | null; attempt: number; counted: boolean; solved: boolean; personal_best: boolean }>(`/api/pair/${eid}/reveal`, { method: "POST", body: JSON.stringify({ session_id: sid }) }),
  skip: (eid: string, sid: string) => j(`/api/pair/${eid}/skip`, { method: "POST", body: JSON.stringify({ session_id: sid }) }),
  availability: (eid: string, sid: string, a: { lat: number; lon: number; radius_m: number }, start: string, end: string, modalities?: string) =>
    j<Partial<Availability>>(`/api/pair/${eid}/availability?${q({ session_id: sid, lat: a.lat, lon: a.lon, radius_m: a.radius_m, start, end, modalities })}`, undefined, 120_000),
};

export function effectiveGsd(cfg: AppConfig, m: Modality, radius_m: number): number {
  return Math.max(cfg.native_gsd_m[m], (2 * radius_m) / cfg.max_px);
}
export const addDays = (day: string, n: number) => {
  const d = new Date(day + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
};
/** How a day is shown before the verdict: as an offset from the effect day ("day -3", "effect day", "day +12"), never
 * as a date. A real date (or a coordinate) would let a well-read player, or a model, answer from memory: big storms,
 * eruptions and fires are known events. After the verdict the date itself is shown. */
export const dayLabel = (day: string, effectDay: string, revealed: boolean): string => {
  if (revealed || !effectDay) return day;
  const n = daysBetween(effectDay, day);
  return n === 0 ? "effect day" : n > 0 ? `day +${n}` : `day ${n}`;
};
export const dayOffset = (day: string, effectDay: string): number => daysBetween(effectDay, day);
export const daysBetween = (a: string, b: string) => Math.round((Date.parse(b + "T00:00:00Z") - Date.parse(a + "T00:00:00Z")) / 86400000);
export const fmtKm = (m: number) => (m >= 10000 ? (m / 1000).toFixed(0) : (m / 1000).toFixed(1)) + " km";
export const fmtGsd = (g: number) => (g >= 1000 ? (g / 1000).toFixed(2) + " km/px" : Math.round(g) + " m/px");

/** Solved = cause right, date inside the cause window, pin inside the cause footprint, after at least one image. */
export const isSolved = (s: Score | null | undefined): boolean =>
  !!s && s.class_correct === true && timeOk(s) && s.pin_km === 0 && (s.n_requests ?? 0) > 0;
/** Right cause but date or place off (after at least one image). */
export const isPartly = (s: Score | null | undefined): boolean =>
  !!s && s.class_correct === true && (s.n_requests ?? 0) > 0 && !isSolved(s);

/** One-line description of an attempt's score: "solved · 20 req" or "cause ✓ · 3 d off · 12 km off · 7 req". */
export function describeBest(b: BestFirst | null | undefined): string {
  if (!b) return "";
  const sc = b.score;
  if (b.solved) return `solved · ${sc.n_requests} req`;
  const parts = [sc.class_correct ? "cause ✓" : "cause ✗"];
  parts.push(timeText(sc));
  parts.push(sc.pin_km == null ? "no pin" : sc.pin_km === 0 ? "place ✓" : `${sc.pin_km} km off`);
  parts.push(`${sc.n_requests} req`);
  return parts.join(" · ");
}
