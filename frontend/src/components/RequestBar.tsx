import { useEffect, useState } from "react";
import { MODALITIES, effectiveGsd, fmtGsd, dayLabel, type DayInfo, type Modality } from "../api";
import { SENSORS } from "../sensors";
import { useStore } from "../store";
import { BOX_SENSORS } from "../ticks";

/** What a request of this sensor on this day would get: from the catalogue listings and what is already fetched. */
function Status({ m }: { m: Modality }) {
  const { brief, reveal, day, availability, dayStatus, overlays } = useStore();
  if (!brief) return null;
  const st = dayStatus(m, day);
  if (st === "fetched") return <span style={{ color: "var(--ok)" }}>fetched</span>;
  // a picture of this sensor and day exists, but from another box: say so, then what this box has
  const other = overlays.some((o) => o.modality === m && o.day === day) ? <span style={{ color: "var(--ok)" }}>fetched elsewhere · </span> : null;
  if (st === "not yet in orbit") return <span style={{ color: "var(--fg-faint)" }}>not yet in orbit</span>;
  if (st === "unknown") return <span style={{ color: "var(--fg-faint)" }}>{other}checking…</span>;
  if (st === "no scene") return <span style={{ color: "var(--bad)" }}>{other}no scene here</span>;
  // strip sensors: what the live catalogue knows over the current box (the case's own list is about its starting area)
  const info: DayInfo | undefined = BOX_SENSORS.includes(m) ? undefined : brief.effect.days[m]?.[day] ?? reveal?.cause.days[m]?.[day];
  const cloud = info?.cloud ?? availability?.[m]?.[day]?.cloud;
  return <span style={{ color: "var(--effect)" }}>{other}scene{cloud != null ? `, cloud ${Math.round(cloud)}%` : ""}</span>;
}

/** The bar on the map: tick the sensors you want (they are requested on "request" and shown on the map), then request. */
export default function RequestBar() {
  const { config, brief, selected, toggleSelected, overlays, day, aoi, request, reveal, bringModalityToFront, inflight } = useStore();
  const [, tick] = useState(0);
  useEffect(() => { if (!inflight.length) return; const t = window.setInterval(() => tick((x) => x + 1), 500); return () => window.clearInterval(t); }, [inflight.length]);
  const waited = inflight.length ? Math.round((Date.now() - Math.min(...inflight.map((j) => j.started))) / 1000) : 0;
  if (!config) return null;
  const dayText = brief ? dayLabel(day, brief.effect.day, !!reveal) : day;
  const shown = overlays.filter((o) => o.day === day).sort((a, b) => b.z - a.z);
  const topMod = shown.find((o) => selected[o.modality])?.modality;
  const nTicked = MODALITIES.filter((m) => selected[m]).length;
  return (
    <div className="glass absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1 rounded-xl p-1 z-10 select-none" data-testid="requestbar">
      {MODALITIES.map((m, i) => {
        const total = overlays.filter((o) => o.modality === m).length;
        const today = shown.filter((o) => o.modality === m).length;
        const on = selected[m];
        return (
          <label key={m} className={`flex items-center gap-1.5 rounded-lg pl-2 pr-2.5 py-1 text-xs whitespace-nowrap cursor-pointer transition-colors ${on ? "text-zinc-100" : "text-zinc-500"}`}
            style={{ background: on ? "var(--bg-3)" : "transparent", border: `1px solid ${on ? "var(--line-strong)" : "transparent"}`, ...(topMod === m ? { boxShadow: "0 0 0 1px var(--act)" } : {}) }}
            title={`${SENSORS[m].name} (${SENSORS[m].tech}): ${SENSORS[m].what}. ${SENSORS[m].sharpness}. Passes ${SENSORS[m].revisit}. Works ${SENSORS[m].where}. Ruined by ${SENSORS[m].blockedBy}.${aoi ? ` At this square: ${fmtGsd(effectiveGsd(config, m, aoi.radius_m))}.` : ""} Key ${i + 1}.`}>
            <input type="checkbox" checked={on} onChange={() => toggleSelected(m)} data-testid={`mod-${m}`} aria-label={`${SENSORS[m].name} (${SENSORS[m].tech})`} />
            <span className="kbd">{i + 1}</span>
            <span className="leading-tight" onClick={(e) => { if (on) { e.preventDefault(); bringModalityToFront(m); } }} title={on ? "click: bring its pictures to the front" : undefined}>
              <span>{SENSORS[m].short}</span>
              <span className="block text-[10px]" data-testid={`status-${m}`}><Status m={m} /></span>
            </span>
            {total > 0 && <span className="text-zinc-400 font-mono text-[10px]" title={`${today} on this day / ${total} fetched`}>{today}<span className="text-zinc-600">/{total}</span></span>}
          </label>);
      })}
      <button className={`btn ${reveal ? "" : "btn-primary"} ml-1 px-4 py-2 whitespace-nowrap min-w-[15.5rem] justify-center`} disabled={!aoi || nTicked === 0} onClick={() => void request()} data-testid="request"
        title={!aoi ? "right-click and drag on the map to draw the area first" : nTicked === 0 ? "tick at least one sensor" : reveal ? `fetch the ticked sensors for ${dayText} to review the case: shown like any picture, logged apart, never counted` : `fetch the ticked sensors (${nTicked}) for the area on ${dayText}; sensors already fetched that day, or with no scene that day, are not asked`}>
        {inflight.length ? <><span className="spin mr-1" />fetching {inflight.length} · {waited}s</> : <>{reveal ? "fetch for review" : "request"} on {dayText}</>} <span className="kbd" style={{ color: reveal ? undefined : "#fff", borderColor: "rgba(255,255,255,.4)", background: "transparent" }}>↵</span>{reveal && <span className="text-[10px] ml-1" style={{ color: "var(--fg-faint)" }}>not counted</span>}</button>
      {(nTicked === 0 || !aoi) && <div className="absolute left-1/2 -translate-x-1/2 -top-6 text-[10.5px] px-2 py-0.5 rounded whitespace-nowrap pointer-events-none fade-in" style={{ color: "var(--act)", background: "rgba(17,20,27,.85)" }} data-testid="tick-hint">
        {nTicked === 0 ? "tick a sensor to request" : "right-drag on the map to draw the area"}</div>}
    </div>
  );
}
