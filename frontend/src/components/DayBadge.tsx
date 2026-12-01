import { addDays, dayLabel } from "../api";
import { useStore } from "../store";

/** The day whose pictures are on the map, with one-day steps; sits on the map so it is never missed. */
export default function DayBadge() {
  const { day, setDay, overlays, selected, brief, reveal } = useStore();
  if (!brief) return null;
  const onDay = overlays.filter((o) => selected[o.modality] && o.day === day).length;
  const effectDay = day === brief.effect.day;
  const inCause = !!reveal && reveal.cause.time_start <= day && day <= reveal.cause.time_end;
  return (
    <div className="glass absolute top-3 left-1/2 -translate-x-1/2 flex items-center gap-2 rounded-xl pl-1.5 pr-3 py-1.5 z-10 select-none" data-testid="daybadge">
      <button className="btn btn-ghost px-2" onClick={() => setDay(addDays(day, -1))} title="previous day (←)">◀</button>
      <div className="text-center leading-tight px-1">
        <div className="mono text-[17px] tracking-wide" title={reveal ? day : "days are counted from the effect day; the date shows after your verdict"}>{dayLabel(day, brief.effect.day, !!reveal)}</div>
        <div className="text-[10.5px] flex items-center justify-center gap-1.5" style={{ color: "var(--fg-dim)" }}>
          <span>{onDay} picture{onDay === 1 ? "" : "s"} this day</span>
          {effectDay && reveal && <span className="chip chip-effect" title="the day the effect was seen">effect day</span>}{inCause && <span className="chip chip-cause">cause window</span>}
        </div>
      </div>
      <button className="btn btn-ghost px-2" onClick={() => setDay(addDays(day, 1))} title="next day (→)">▶</button>
    </div>
  );
}
