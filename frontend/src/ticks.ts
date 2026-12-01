import { daysBetween, type Availability, type DayInfo, type Modality } from "./api";

/** Sensors whose scenes are narrow strips: whether a day has a picture depends on where the box is. Their "scene" /
 * "no scene" comes only from the live catalogue for the current box (the search the fetch server makes). The case's
 * own list (made for its starting area) only draws faint "near the starting area" ticks. MODIS / VIIRS cover the
 * globe daily, so their list is used as it is. */
export const BOX_SENSORS: readonly Modality[] = ["sentinel2_rgb", "landsat_rgb", "sentinel1_sar"];

type Listing = Record<string, DayInfo>;

// here: fetched with the current box (full green) · got: fetched with any box (another box: half green on top) ·
// fetchable: a scene over the current box (red; under a half green, the red bottom half) · near: only the case's own
// list has a scene, for its starting area, not known over the current box (faint white; under a half green, the white
// bottom half). Stepping and row clicks never land on a white-only day.
export type Tick = { d: string; pct: number; title: string; fetchable: boolean; got: boolean; here: boolean; near: boolean };

/** Nearest tick day to `d` (by days), optionally only among fetched ones; null when the row has none. */
export function nearestTick(ticks: Tick[], d: string, fetchedOnly: boolean): string | null {
  let best: string | null = null, bd = Infinity;
  for (const t of ticks) {
    if (t.near || (fetchedOnly && !t.got)) continue;
    const dist = Math.abs(daysBetween(d, t.d));
    if (dist < bd) { bd = dist; best = t.d; }
  }
  return best;
}
/** The tick strictly before / after `d` (by days), optionally only among fetched ones. */
export function stepTick(ticks: Tick[], d: string, dir: -1 | 1, fetchedOnly: boolean): string | null {
  let best: string | null = null, bd = Infinity;
  for (const t of ticks) {
    if (t.near || (fetchedOnly && !t.got)) continue;
    const dist = daysBetween(d, t.d) * dir;
    if (dist > 0 && dist < bd) { bd = dist; best = t.d; }
  }
  return best;
}

export function buildTicks(m: Modality, listings: Listing[], availability: Availability | null, got: Set<string>, gotHere: Set<string>, from: string, to: string, n: number, lab: (d: string) => string = (d) => d): Tick[] {
  const box = BOX_SENSORS.includes(m);   // strip sensor: red only from the live catalogue for the current box
  const days: Record<string, { n_scenes: number; cloud: number | null; coverage: number | null; fetchable: boolean; near: boolean }> = {};
  for (const [d, v] of Object.entries(availability?.[m] ?? {})) if (d >= from && d <= to) days[d] = { n_scenes: v.n_scenes, cloud: v.cloud, coverage: null, fetchable: v.n_scenes > 0, near: false };
  for (const src of listings) for (const [d, v] of Object.entries(src)) {
    if (d < from || d > to) continue;
    if (!box) days[d] = { n_scenes: v.n_scenes, cloud: v.cloud, coverage: v.coverage, fetchable: v.fetchable, near: false };
    else if (!days[d]?.fetchable && (v.n_scenes > 0 || v.fetchable)) days[d] = { n_scenes: v.n_scenes, cloud: v.cloud, coverage: v.coverage, fetchable: false, near: true };
  }
  // a fetched day with no entry yet: a strip sensor knows nothing over the current box (only that it was fetched)
  for (const key of got) { const [mm, d] = key.split("|"); if (mm === m && d >= from && d <= to && !days[d]) days[d] = { n_scenes: 0, cloud: null, coverage: null, fetchable: !box, near: false }; }
  return Object.entries(days).filter(([d, v]) => v.n_scenes > 0 || v.fetchable || v.near || got.has(`${m}|${d}`)).map(([d, v]) => {
    const isGot = got.has(`${m}|${d}`), isHere = gotHere.has(`${m}|${d}`) || (!box && isGot);
    const over = v.fetchable ? (box ? "scene over this box" : "scene") : v.near ? "listed near the starting area (not known over this box)" : "no scene known over this box";
    const what = isHere ? " · fetched with this box" : isGot ? ` · fetched with another box · ${over}` : v.near ? " · listed near the starting area (not known over your box)" : v.fetchable ? (box ? " · scene over your box, not fetched yet" : " · scene, not fetched yet") : " (no local frame)";
    const cov = v.coverage != null ? ` coverage ${v.coverage.toFixed(0)}%${v.near ? " of the starting area" : ""}` : "";
    return { d, pct: (100 * daysBetween(from, d)) / n, fetchable: v.fetchable, got: isGot, here: isHere, near: v.near && !isGot,
      title: `${lab(d)}${cov}${v.cloud != null ? ` cloud ${v.cloud}%` : ""}${what}` };
  });
}
