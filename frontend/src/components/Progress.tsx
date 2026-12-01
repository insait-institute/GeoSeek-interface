import { useEffect, useState } from "react";
import { useStore } from "../store";
import { SENSORS } from "../sensors";
import { dayLabel } from "../api";

/** What the app is waiting on: live fetches (with elapsed seconds) and images not yet decoded by the browser. */
export default function Progress() {
  const inflight = useStore((s) => s.inflight);
  const overlays = useStore((s) => s.overlays);
  const effectDay = useStore((s) => s.brief?.effect.day ?? "");
  const revealed = useStore((s) => !!s.reveal);
  const [, tick] = useState(0);
  useEffect(() => {
    if (!inflight.length) return;
    const t = window.setInterval(() => tick((x) => x + 1), 500);
    return () => window.clearInterval(t);
  }, [inflight.length]);
  const loading = overlays.filter((o) => !o.loaded);
  if (!inflight.length && !loading.length) return null;
  return (
    <div className="glass fade-in absolute top-3 right-3 z-10 w-64 rounded-xl p-2.5 text-xs" data-testid="progress">
      {inflight.map((j) => (
        <div key={j.id} className="flex items-center gap-2 py-0.5">
          <span className="spin" />
          <span className="flex-1 truncate">fetching {SENSORS[j.modality].name} ({SENSORS[j.modality].tech}) · {dayLabel(j.day, effectDay, revealed)}</span>
          <span className="mono" style={{ color: "var(--fg-dim)" }}>{Math.round((Date.now() - j.started) / 1000)}s</span>
        </div>))}
      {loading.map((o) => (
        <div key={o.id} className="flex items-center gap-2 py-0.5 text-zinc-400">
          <span className="spin spin-blue" />
          <span className="flex-1 truncate">loading image · {SENSORS[o.modality].name} · {dayLabel(o.day, effectDay, revealed)}</span>
        </div>))}
      {inflight.length > 0 && <div className="text-[10px] mt-1" style={{ color: "var(--fg-faint)" }}>first fetch of a scene downloads it (3–40 s); repeats come from the cache</div>}
    </div>
  );
}
