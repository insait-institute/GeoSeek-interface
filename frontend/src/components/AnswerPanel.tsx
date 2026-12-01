import { useStore } from "../store";
import { daysBetween, addDays, dayLabel, dayOffset } from "../api";

/** The answer: the cause (a list), where (pin on the map), when (the day shown, or a window of days). */
export default function AnswerPanel() {
  const { brief, answer, setAnswer, mode, setMode, pin, doReveal, busy, inflight, dayPinned, unpinDay, day, setWindow } = useStore();
  const from = answer.day_from ?? day, to = answer.day_to ?? from;
  const nDays = from && to ? Math.abs(daysBetween(from, to)) + 1 : 0;
  if (!brief) return null;
  const e0 = brief.effect.day;
  const lab = (d: string) => dayLabel(d, e0, false);   // the panel exists only before the verdict: offsets, never dates
  const fromOffset = (ev: React.ChangeEvent<HTMLInputElement>, other: string, isFrom: boolean) => {
    const v = ev.target.value; if (v === "" || Number.isNaN(Number(v))) return;
    const d = addDays(e0, Math.round(Number(v)));
    if (isFrom) setWindow(d, other); else setWindow(other, d);
  };
  const cannotTell = answer.cause_class === "cannot_tell";
  const needPin = !!answer.cause_class && !cannotTell && !pin;
  const needConf = !!answer.cause_class && !needPin && answer.confidence == null;
  const ready = !!answer.cause_class && !needPin && !needConf;
  return (
    <div className="panel flex flex-col gap-3" data-testid="answer-panel">
      <div>
        <h2>1 · What caused it?</h2>
        <div className="flex flex-col gap-1">
          {brief.cause_options.map((o) => (
            <label key={o.slug} className={`flex items-start gap-2 text-xs cursor-pointer rounded-lg px-2 py-1.5 transition-colors ${answer.cause_class === o.slug ? "" : "hover:bg-[var(--bg-3)]"}`} style={answer.cause_class === o.slug ? { background: "rgba(94,162,255,.12)", boxShadow: "inset 0 0 0 1px rgba(94,162,255,.5)" } : {}} title={o.definition}>
              <input type="radio" name="cause" className="mt-0.5" checked={answer.cause_class === o.slug} onChange={() => setAnswer({ cause_class: o.slug })} data-testid={`opt-${o.slug}`} />
              <span><b>{o.label}</b>{o.definition && <span style={{ color: "var(--fg-dim)" }}> — {o.definition}</span>}</span>
            </label>))}
        </div>
      </div>
      <div>
        <h2>2 · Where was it?</h2>
        <div className="flex items-center gap-2">
          <button className={`btn ${mode === "pin" ? "btn-on" : ""} ${needPin ? "btn-accent" : ""}`} onClick={() => setMode(mode === "pin" ? "none" : "pin")} data-testid="pin" disabled={cannotTell}>📍 {pin ? "move the pin" : "pin the cause"}</button>
          <span className="mono text-xs" style={{ color: pin ? "var(--act)" : "var(--fg-faint)" }}>{cannotTell ? "no pin needed" : pin ? "pin placed ✓" : mode === "pin" ? "now click on the map" : "click, then click the map"}</span>
        </div>
      </div>
      <div>
        <h2>3 · When did it happen?</h2>
        <div className="flex items-center gap-2 text-xs flex-wrap" data-testid="answer-when"
          title="one day, or a window of days, counted from the effect day (0; negative = before it). Step the map to the day you see the cause start and press 'start = this day'; step on and press 'end = this day'. Or type the day numbers, or double-click the timeline and slide. Real dates show after your verdict.">
          <span style={{ color: "var(--fg-dim)" }}>day</span>
          <input type="number" className="field w-20 mono" value={dayOffset(from, e0)} step={1} onChange={(ev) => fromOffset(ev, to, true)} data-testid="answer-day" />
          <span style={{ color: "var(--fg-faint)" }}>→ day</span>
          <input type="number" className="field w-20 mono" value={dayOffset(to, e0)} step={1} onChange={(ev) => fromOffset(ev, from, false)} data-testid="answer-day-to" />
          <span className="chip mono" title="how many days your answer spans">{nDays} day{nDays === 1 ? "" : "s"}</span>
        </div>
        <div className="flex items-center gap-3 mt-1.5 text-[11px] flex-wrap">
          <button className="btn py-0.5 px-2" onClick={() => setWindow(day, to < day ? day : to)} title={`start on the day shown on the map (${lab(day)})`} data-testid="start-map-day">start = this day</button>
          <button className="btn py-0.5 px-2" onClick={() => setWindow(from > day ? day : from, day)} title={`end on the day shown on the map (${lab(day)})`} data-testid="end-map-day">end = this day</button>
          {dayPinned
            ? <button className="underline decoration-dotted" style={{ color: "var(--effect)" }} onClick={unpinDay} title="use the day shown on the map again (one day)" data-testid="follow-map">follow the map day</button>
            : <span className="chip" title="the answer follows the map until you set days" data-testid="answer-day-text">= the day shown on the map</span>}
        </div>
      </div>
      <div>
        <h2>4 · How sure are you?</h2>
        <div className="flex items-center gap-1 text-xs flex-wrap" data-testid="confidence" title="your own confidence in this answer: 1 = a guess, 10 = certain. Saved with the answer; it does not change the score.">
          <span className="mr-1" style={{ color: "var(--fg-faint)" }}>guess</span>
          {Array.from({ length: 10 }, (_, i) => i + 1).map((v) => (
            <button key={v} className={`btn px-2 py-0.5 mono ${answer.confidence === v ? "btn-on" : ""}`} onClick={() => setAnswer({ confidence: v })} data-testid={`conf-${v}`}>{v}</button>))}
          <span className="ml-1" style={{ color: "var(--fg-faint)" }}>certain</span>
        </div>
      </div>
      <div className="flex items-center gap-3 pt-1">
        <button className="btn btn-accent px-4 py-2 font-semibold" disabled={busy > 0 || inflight.length > 0 || !ready} onClick={() => void doReveal()} data-testid="reveal" title={inflight.length ? "wait for the pictures on their way: every request counts toward this answer" : "reveals the truth and scores your cause, place and days"}>✓ Confirm answer</button>
        <span className="text-xs" style={{ color: needPin ? "var(--act)" : "var(--fg-faint)" }} data-testid="confirm-hint">{!answer.cause_class ? "pick a cause to continue" : needConf ? "pick how sure you are (1–10)" : needPin ? "pin the cause on the map first (or choose \"cannot tell\")" : "checks cause, place and days"}</span>
      </div>
    </div>
  );
}
