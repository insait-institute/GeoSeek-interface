import { memo, useEffect, useMemo, useState } from "react";
import { api, MODALITIES, daysBetween, addDays, dayLabel, dayOffset, type Modality } from "../api";
import { sameBox, useStore } from "../store";
import { buildTicks, nearestTick, stepTick, type Tick } from "../ticks";
import { SENSORS } from "../sensors";

/** One sensor's tick row. Memoised: it only re-renders when availability, listings or the span change, never
 * when the day cursor moves. Ticks closer than the eye can tell apart (0.2 % of the row) are drawn as one, the
 * fetched one first, so a view of several years draws at most ~500 marks per row instead of one per day; a click
 * still lands on the nearest real day. */
const TickRow = memo(function TickRow({ label, ticks, dim, from, n, onPick }: { label: string; ticks: Tick[]; dim: string; from: string; n: number; onPick: (day: string) => void }) {
  const drawn = useMemo(() => {
    const rank = (t: Tick) => (t.here ? 4 : t.got ? 3 : t.fetchable ? 2 : t.near ? 1 : 0);
    const cells = new Map<number, Tick>();
    for (const t of ticks) { const c = Math.round(t.pct * 5), o = cells.get(c); if (!o || rank(t) > rank(o)) cells.set(c, t); }
    return [...cells.values()];
  }, [ticks]);
  return (
    <div className="flex items-center h-3 mb-0.5">
      <div className="w-40 shrink-0 text-[10px] whitespace-nowrap" style={{ color: dim ? "var(--fg-faint)" : "var(--fg-dim)" }}>{label}{dim}</div>
      <div className="relative flex-1 h-3 overflow-hidden cursor-pointer" data-testid="tick-row" title="click: jump to this sensor's nearest day with a scene"
        onClick={(ev) => {
          const r = ev.currentTarget.getBoundingClientRect();
          const d = addDays(from, Math.round(Math.max(0, Math.min(1, (ev.clientX - r.left) / Math.max(1, r.width))) * n));
          const t = nearestTick(ticks, d, false);
          if (t) onPick(t);
        }}>
        {drawn.map((t) => t.got && !t.here
          // fetched with another box: green top half; the bottom half says what the current box has that day
          ? <div key={t.d} className="absolute top-0.5 w-0.5 h-2.5" style={{ left: t.pct + "%" }} title={t.title} data-got={1} data-here={0} data-near={0}>
              <div className="absolute top-0 inset-x-0 h-1.5 bg-emerald-300" />
              {t.fetchable ? <div className="absolute bottom-0 inset-x-0 h-1 bg-red-400/80" /> : t.near ? <div className="absolute bottom-0 inset-x-0 h-1 bg-white/40" /> : null}
            </div>
          : <div key={t.d} className={`absolute ${t.here ? "top-0.5 w-0.5 h-2.5 bg-emerald-300" : t.fetchable ? "top-0.5 w-px h-2 bg-red-400/80" : t.near ? "top-1 w-px h-1.5 bg-white/40" : "top-0.5 w-px h-2 bg-zinc-600"}`} style={{ left: t.pct + "%" }} title={t.title} data-got={t.got ? 1 : 0} data-here={t.here ? 1 : 0} data-near={t.near ? 1 : 0} />)}
      </div>
    </div>);
});


export default function TimeScrubber() {
  const brief = useStore((s) => s.brief);
  const day = useStore((s) => s.day);
  const setDay = useStore((s) => s.setDay);
  const selected = useStore((s) => s.selected);
  const reveal = useStore((s) => s.reveal);
  const config = useStore((s) => s.config);
  const availability = useStore((s) => s.availability);
  const range = useStore((s) => s.range);
  const answer = useStore((s) => s.answer);
  const setWindow = useStore((s) => s.setWindow);
  const [anchor, setAnchor] = useState<string | null>(null);   // double-click set this edge; sliding moves the other
  const [fetchedOnly, setFetchedOnly] = useState(false);        // prev/next scene buttons jump only between fetched (green) days
  const caseId = useStore((s) => s.eventId);
  useEffect(() => { setFetchedOnly(false); }, [caseId]);          // a new case starts from zero state
  const setRange = useStore((s) => s.setRange);
  const panRange = useStore((s) => s.panRange);
  const extendLookup = useStore((s) => s.extendLookup);
  const lookup = useStore((s) => s.lookup);
  const [looking, setLooking] = useState<string | null>(null);  // "looking further back…" while the catalogue is asked beyond the known window
  const from = range.from, to = range.to;
  const n = Math.max(1, daysBetween(from, to));
  const overlays = useStore((s) => s.overlays);
  const got = useMemo(() => new Set(overlays.map((o) => `${o.modality}|${o.day}`)), [overlays]);
  // fetched with the current box (full green); fetched only with other boxes shows half green
  const requests = useStore((s) => s.requests);
  const aoi = useStore((s) => s.aoi);
  const gotHere = useMemo(() => new Set(aoi ? requests.filter((r) => r.result.status === "ok" && sameBox(r, aoi)).map((r) => `${r.modality}|${r.result.day ?? r.time}`) : []), [requests, aoi]);
  useEffect(() => { setLooking(null); }, [availability]);
  const rows = useMemo(() => {
    if (!brief || !config) return [];
    const lab = (d: string) => dayLabel(d, brief.effect.day, !!reveal);
    // the sensor's first year is a date: before the verdict only "not yet in orbit" (it would date the case)
    return MODALITIES.map((m) => ({ m, label: `${SENSORS[m].short} (${SENSORS[m].tech})`, dim: to < config.cutoffs[m] ? (reveal ? ` · from ${config.cutoffs[m].slice(0, 4)}` : " · not yet in orbit") : "",
      ticks: buildTicks(m, [brief.effect.days[m] ?? {}, reveal?.cause.days[m] ?? {}], availability, got, gotHere, from, to, n, lab) }));
  }, [brief, config, reveal, availability, got, gotHere, from, to, n]);
  // every known scene of the ticked sensors (all sensors when none is ticked) over the whole catalogue window, for
  // the ◀ scene / scene ▶ steps: built when the data changes, not on every move of the day
  const stepMods = MODALITIES.filter((m) => selected[m]).join(",");
  const knownTicks = useMemo(() => {
    if (!brief) return [];
    const ms = stepMods ? (stepMods.split(",") as Modality[]) : MODALITIES;
    return ms.flatMap((m) => buildTicks(m, [brief.effect.days[m] ?? {}, reveal?.cause.days[m] ?? {}], availability, got, gotHere, lookup.from || from, lookup.to || to, 1));
  }, [brief, reveal, availability, got, gotHere, lookup.from, lookup.to, from, to, stepMods]);
  if (!brief || !config) return null;
  const pct = (d: string) => (100 * daysBetween(from, d)) / n;
  const e = brief.effect;
  const lab = (d: string) => dayLabel(d, e.day, !!reveal);
  const dayAt = (ev: React.MouseEvent<HTMLDivElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const k = Math.round(Math.max(0, Math.min(1, (ev.clientX - r.left) / Math.max(1, r.width))) * n);
    return addDays(from, k);
  };
  const win = answer.day_from ? { a: answer.day_from, b: answer.day_to ?? answer.day_from } : null;
  const shownRows = rows.filter((r) => selected[r.m]);
  /** Zoom the span by `factor` (<1 in, >1 out) keeping `at` where it is on the strip. */
  const zoom = (factor: number, at: string = day) => {
    const span = Math.max(6, Math.round(n * factor));
    const frac = Math.max(0, Math.min(1, daysBetween(from, at) / n));
    const newFrom = addDays(at, -Math.round(span * frac));
    setRange(newFrom, addDays(newFrom, span));
  };
  /** Previous / next day with a scene over the ticked sensors, searched over the whole catalogue window we know
   * (not only the view); the view pans to the day. Nothing known that way: ask the catalogue further out. */
  const jump = (dir: -1 | 1) => {
    const t = stepTick(knownTicks, day, dir, fetchedOnly);
    if (t) { setLooking(null); setDay(t); return; }
    if (fetchedOnly) { setLooking(dir < 0 ? "no fetched picture earlier than this" : "no fetched picture later than this"); return; }
    setLooking(dir < 0 ? "no known scene earlier: asking the catalogue further back…" : "no known scene later: asking the catalogue further forward…");
    extendLookup(dir);
  };
  return (
    <div className="px-4 py-2 select-none overflow-hidden" style={{ background: "var(--bg-1)", borderTop: "1px solid var(--line)" }} data-testid="scrubber">
      <div className="relative h-6 mb-1 ml-40 overflow-visible" data-testid="scrubber-strip" style={{ cursor: anchor ? "col-resize" : "pointer" }}
        title={reveal ? "click: show that day" : "click: show that day · double-click, then slide and click again: set the days of your answer"}
        onClick={(ev) => { if (anchor) { setAnchor(null); } else setDay(dayAt(ev)); }}
        onDoubleClick={(ev) => { if (reveal) return; const d = dayAt(ev); setAnchor(d); setWindow(d, d); setDay(d); }}
        onMouseMove={(ev) => { if (anchor && !reveal) { const d = dayAt(ev); setWindow(anchor, d); if (d !== day) setDay(d); } }}
        onWheel={(ev) => { zoom(ev.deltaY > 0 ? 2 : 0.5, dayAt(ev)); }}>
        {win && <div className="absolute inset-y-0 bg-amber-300/25 border-x border-amber-300/80 rounded-sm" style={{ left: pct(win.a) + "%", width: Math.max(0.3, pct(addDays(win.b, 1)) - pct(win.a)) + "%" }} title={`your answer: ${lab(win.a)}${win.b !== win.a ? ` → ${lab(win.b)}` : ""}`} data-testid="answer-window" />}
        {reveal && <div className="absolute inset-y-0 bg-blue-500/20 border-x border-blue-400/60 rounded-sm" style={{ left: pct(reveal.effect.time_start) + "%", width: Math.max(0.3, pct(addDays(reveal.effect.time_end, 1)) - pct(reveal.effect.time_start)) + "%" }} title="effect window (revealed)" />}
        {reveal && <div className="absolute inset-y-0 bg-red-500/25 border-x border-red-400/60 rounded-sm" style={{ left: pct(reveal.cause.time_start) + "%", width: Math.max(0.3, pct(addDays(reveal.cause.time_end, 1)) - pct(reveal.cause.time_start)) + "%" }} title="cause window" />}
        {/* the effect day: the one day the player is given */}
        <div className="absolute inset-y-0 w-0.5 bg-blue-400 pointer-events-none" style={{ left: pct(e.day) + "%" }} data-testid="effect-day-mark" />
        <div className="absolute -top-0.5 w-2.5 h-2.5 rounded-full bg-blue-400 border border-black pointer-events-none" style={{ left: `calc(${pct(e.day)}% - 5px)` }} />
        <div className="absolute top-0 text-[10px] font-semibold whitespace-nowrap pointer-events-none px-1 rounded" style={{ left: `calc(${pct(e.day)}% + 6px)`, color: "#bcd6ff", background: "rgba(17,20,27,.7)" }}>{reveal ? `effect seen ${e.day}` : "effect day"}</div>
        <div className="absolute inset-y-0 w-px bg-amber-300" style={{ left: pct(day) + "%" }} />
        {looking && !anchor && <div className="absolute right-1 top-0.5 text-[10.5px] px-1.5 rounded pointer-events-none fade-in" style={{ color: "var(--act)", background: "rgba(17,20,27,.85)" }} data-testid="looking">{looking}</div>}
        {anchor && <div className="absolute right-1 top-0.5 text-[10.5px] px-1.5 rounded pointer-events-none" style={{ color: "var(--act)", background: "rgba(17,20,27,.85)" }} data-testid="window-hint">slide to the other end of your days (the map follows), click to finish</div>}
      </div>
      <div className="relative">
        {shownRows.map((r) => <TickRow key={r.m} label={r.label} ticks={r.ticks} dim={r.dim} from={from} n={n} onPick={setDay} />)}
        {shownRows.length === 0 && <div className="h-3 mb-0.5 ml-40 text-[10px]" style={{ color: "var(--fg-faint)" }}>tick sensors in the bar on the map: a red tick then marks every day that sensor has a scene over your area (green once fetched); click a row to jump to its nearest scene</div>}
        <div className="absolute top-0 bottom-0 w-px bg-amber-300/60 pointer-events-none" style={{ left: `calc(10rem + ${pct(day)}% * (100% - 10rem) / 100%)` }} />
      </div>
      <div className="flex items-center gap-1.5 mt-1 text-xs [&_button]:whitespace-nowrap [&_button]:py-0.5 [&_button]:px-1.5" data-testid="scrubber-controls">
        <button className="btn ml-40" onClick={() => panRange(-1)} title="slide the view back by half its width (the day stays)" data-testid="earlier">◀◀</button>
        <input type="range" className="flex-1 min-w-[80px]" min={0} max={n} value={Math.max(0, Math.min(n, daysBetween(from, day)))} onChange={(ev) => setDay(addDays(from, Number(ev.target.value)))} data-testid="day-slider" title="the day shown, within the view" />
        <button className="btn" onClick={() => panRange(1)} title="slide the view forward by half its width (the day stays)" data-testid="later">▶▶</button>
        <span className="mono text-[10px] whitespace-nowrap" style={{ color: "var(--fg-faint)" }} title="the view: zoom with ＋ / － or the mouse wheel over the strip, slide with ◀◀ ▶▶" data-testid="span">{lab(from)} → {lab(to)}</span>
        <button className="btn" onClick={() => zoom(0.5)} title="zoom in around the day shown" data-testid="zoom-in">＋</button>
        <button className="btn" onClick={() => zoom(2)} title="zoom out around the day shown" data-testid="zoom-out">－</button>
        <span style={{ color: "var(--line-strong)" }}>|</span>
        <button className="btn" onClick={() => setDay(addDays(day, -1))} title="one day back (←)">◀</button>
        {reveal
          ? <input type="date" className="field w-36 py-0.5" value={day} min="2000-02-24" onChange={(ev) => ev.target.value && setDay(ev.target.value)} data-testid="day-input" title="type any day" />
          : <label className="flex items-center gap-1 whitespace-nowrap" title="days counted from the effect day (0): negative = before it. The date shows after your verdict."><span style={{ color: "var(--fg-dim)" }}>day</span>
              <input type="number" className="field w-20 py-0.5 mono" value={dayOffset(day, e.day)} step={1} onChange={(ev) => ev.target.value !== "" && !Number.isNaN(Number(ev.target.value)) && setDay(addDays(e.day, Math.round(Number(ev.target.value))))} data-testid="day-input" /></label>}
        <button className="btn" onClick={() => setDay(addDays(day, 1))} title="one day forward (→)">▶</button>
        <button className="btn" onClick={() => setDay(e.day)} title="back to the day the effect was seen" data-testid="to-effect-day" style={{ color: "#bcd6ff" }}>● effect day</button>
        <span style={{ color: "var(--line-strong)" }}>|</span>
        <button className="btn" onClick={() => jump(-1)} title="previous day with a scene (for the ticked sensors; for any sensor when none is ticked; only fetched days when the switch is on)" data-testid="prev-scene">◀ scene</button>
        <button className="btn" onClick={() => jump(1)} title="next day with a scene (for the ticked sensors; for any sensor when none is ticked; only fetched days when the switch is on)" data-testid="next-scene">scene ▶</button>
        <label className="flex items-center gap-1 text-[10.5px] whitespace-nowrap" style={{ color: fetchedOnly ? "var(--ok)" : "var(--fg-dim)" }} title="step only between days you have already fetched (green ticks)">
          <input type="checkbox" checked={fetchedOnly} onChange={(ev) => { setFetchedOnly(ev.target.checked); const st = useStore.getState(); if (st.eventId) void api.log(st.session_id, st.eventId, "set_fetched_only", { on: ev.target.checked }); }} data-testid="fetched-only" /> fetched only</label>
      </div>
    </div>
  );
}
