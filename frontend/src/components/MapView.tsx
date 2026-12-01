import { useEffect, useRef, useState } from "react";
import maplibregl, { type GeoJSONSource, type LngLat } from "maplibre-gl";
import { useStore, type Overlay } from "../store";
import type { Period } from "../api";

const BLUE = "#4a90ff", RED = "#ff2d2d", AMBER = "#fbbf24", BROWN = "#a0522d";   // brown: the start point after the verdict
const OUTLINE_TOP = "effect-fill";  // overlays are kept below this layer

function periodsFC(track: Period[]): GeoJSON.FeatureCollection {
  return { type: "FeatureCollection", features: track.filter((p) => p.footprint).map((p, i) => ({ type: "Feature", properties: { period: i, from: p.from, to: p.to }, geometry: p.footprint! })) };
}
/** Every period's anchor point; `current` marks the period on the scrubber day (its nearest one when none contains it). */
function markerFC(track: Period[], day: string): GeoJSON.FeatureCollection {
  const cur = track.find((t) => t.from <= day && day <= t.to) ?? nearest(track, day);
  return { type: "FeatureCollection", features: track.map((p) => ({ type: "Feature", properties: { current: p === cur ? 1 : 0, from: p.from, to: p.to }, geometry: { type: "Point", coordinates: [p.lon, p.lat] } })) };
}
/** Before the verdict the effect is one point: the anchor, always "current". */
function anchorFC(a: { lat: number; lon: number }): GeoJSON.FeatureCollection {
  return { type: "FeatureCollection", features: [{ type: "Feature", properties: { current: 1 }, geometry: { type: "Point", coordinates: [a.lon, a.lat] } }] };
}
function nearest(track: Period[], day: string): Period | undefined {
  let best: Period | undefined, bd = Infinity;
  for (const p of track) { const d = day < p.from ? Date.parse(p.from) - Date.parse(day) : Date.parse(day) - Date.parse(p.to); if (d < bd) { bd = d; best = p; } }
  return best;
}
/** Bounds around a point, padded so it gets a sensible view (~0.5° each side). */
function rect(lat: number, lon: number, halfE: number, halfN: number): GeoJSON.Polygon {
  const dlat = halfN / 111320, dlon = halfE / (111320 * Math.max(Math.cos((lat * Math.PI) / 180), 1e-6));
  return { type: "Polygon", coordinates: [[[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat], [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]] };
}
function inQuad(c: number[][], lng: number, lat: number): boolean {
  let inside = false;
  for (let i = 0, j = c.length - 1; i < c.length; j = i++) {
    const [xi, yi] = c[i], [xj, yj] = c[j];
    if (yi > lat !== yj > lat && lng < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const dayFilter = (day: string, inside: boolean): maplibregl.FilterSpecification =>
  inside ? ["all", ["<=", ["get", "from"], day], [">=", ["get", "to"], day]] : ["any", [">", ["get", "from"], day], ["<", ["get", "to"], day]];

function addSideLayers(map: maplibregl.Map, side: "effect" | "cause", color: string) {
  map.addSource(side, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addSource(`${side}-marker`, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  if (side === "effect") map.addLayer({ id: OUTLINE_TOP, type: "fill", source: side, paint: { "fill-color": color, "fill-opacity": 0.06 } });
  else map.addLayer({ id: "cause-fill", type: "fill", source: side, paint: { "fill-color": color, "fill-opacity": 0.06 } });
  map.addLayer({ id: `${side}-solid`, type: "line", source: side, paint: { "line-color": color, "line-width": 2, "line-opacity": 0.5 } });
  map.addLayer({ id: `${side}-dashed`, type: "line", source: side, paint: { "line-color": color, "line-width": 1.5, "line-opacity": 0.5, "line-dasharray": [3, 3] } });
  // anchor points: the period in view solid, the other periods hollow
  map.addLayer({ id: `${side}-pt-other`, type: "circle", source: `${side}-marker`, filter: ["==", ["get", "current"], 0],
    paint: { "circle-radius": 4, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": color, "circle-stroke-width": 1.5, "circle-stroke-opacity": 0.7 } });
  map.addLayer({ id: `${side}-pt`, type: "circle", source: `${side}-marker`, filter: ["==", ["get", "current"], 1],
    paint: { "circle-radius": 6, "circle-color": color, "circle-opacity": 0.9, "circle-stroke-color": "#000", "circle-stroke-width": 1.5 } });
}

/** Drag with Shift held: any rectangle. Its centre is the drag's centre; half_e / half_n are its half-extents in
 * metres; radius_m (the model's square) is the larger of the two, so the fetched square always contains it. */
function rectFromDrag(s: LngLat, e: LngLat) {
  const lat0 = (s.lat + e.lat) / 2;
  const halfN = Math.abs(e.lat - s.lat) * 111320 / 2, halfE = Math.abs(e.lng - s.lng) * 111320 * Math.cos((lat0 * Math.PI) / 180) / 2;
  if (Math.max(halfE, halfN) < 25) return null;
  const he = Math.max(25, Math.round(halfE)), hn = Math.max(25, Math.round(halfN));
  return { lat: +lat0.toFixed(5), lon: +((s.lng + e.lng) / 2).toFixed(5), radius_m: Math.max(he, hn), half_e_m: he, half_n_m: hn };
}

export default function MapView() {
  const el = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [ready, setReady] = useState(false);
  const [shift, setShift] = useState(false);
  const [zoom, setZoom] = useState(0);   // exposed as data-zoom so tests (and people) know the map is positioned
  const fittedRef = useRef<string | null>(null);
  const dragStart = useRef<LngLat | null>(null);
  const { config, brief, eventId, day, reveal, overlays, selected, aoi, mode, pin } = useStore();

  // ---- create the map once
  useEffect(() => {
    if (!el.current || !config || mapRef.current) return;
    // No basemap by default: terrain, coastlines or rivers would give the location away before any picture is
    // requested. The canvas is a plain neutral; only fetched pictures, the effect point, the area and the pin show.
    const tiles = !config.basemap.tiles ? [] : config.basemap.subdomains.length ? config.basemap.subdomains.map((s) => config.basemap.tiles.replace("{s}", s)) : [config.basemap.tiles];
    const map = new maplibregl.Map({
      container: el.current, center: [0, 20], zoom: 2, attributionControl: false, boxZoom: false,   // Shift+drag and right-drag draw the request area
      dragRotate: false, pitchWithRotate: false, touchPitch: false,   // no rotation: a turned map only confuses
      style: { version: 8, sources: tiles.length ? { base: { type: "raster", tiles, tileSize: 256, attribution: config.basemap.attribution } } : {},
        layers: [{ id: "bg", type: "background", paint: { "background-color": "#e4e4e7" } },
          ...(tiles.length ? [{ id: "base", type: "raster" as const, source: "base", paint: { "raster-saturation": -0.6, "raster-opacity": 0.9 } }] : [])] },
    });
    map.keyboard.disableRotation(); map.touchZoomRotate.disableRotation();   // nor by Shift + arrows or two fingers
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 160, unit: "metric" }), "bottom-left");
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-left");
    map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");
    map.on("load", () => {
      addSideLayers(map, "effect", BLUE);
      addSideLayers(map, "cause", RED);
      map.addSource("aoi", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "aoi-line", type: "line", source: "aoi", paint: { "line-color": AMBER, "line-width": 2 } });
      // after the verdict: the start point (the effect point and day the player was given), brown, under the pin
      map.addSource("start", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "start-pt", type: "circle", source: "start", paint: { "circle-radius": 7, "circle-color": BROWN, "circle-stroke-color": "#000", "circle-stroke-width": 2 } });
      const tip = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 10 });
      map.on("mouseenter", "start-pt", (e) => {
        const b = useStore.getState().brief; const f = e.features?.[0];
        if (!b || !f || f.geometry.type !== "Point") return;
        tip.setLngLat(f.geometry.coordinates as [number, number]).setText(`start point: the effect point and day you were given (day 0, ${b.effect.day})`).addTo(map);
      });
      map.on("mouseleave", "start-pt", () => tip.remove());
      map.addSource("pin", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "pin-pt", type: "circle", source: "pin", paint: { "circle-radius": 7, "circle-color": AMBER, "circle-stroke-color": "#000", "circle-stroke-width": 2 } });
      fittedRef.current = null;
      setReady(true);  // re-runs the sync effects now that the layers exist
    });
    // Right-drag, or Shift + left-drag, draws the request area, any rectangle (the map does not pan meanwhile);
    // the mouse alone is enough to play. Native listeners: the map's own events skip the right button.
    const canvas = map.getCanvas();
    const at = (ev: MouseEvent) => { const r = canvas.getBoundingClientRect(); return map.unproject([ev.clientX - r.left, ev.clientY - r.top]); };
    canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
    canvas.addEventListener("mousedown", (ev) => {
      if (!(ev.button === 2 || (ev.button === 0 && ev.shiftKey))) return;   // drawing works while solving and while reviewing alike
      dragStart.current = at(ev); map.dragPan.disable(); ev.preventDefault();
    });
    canvas.addEventListener("mousemove", (ev) => {
      const s = dragStart.current; if (!s) return;
      const r = rectFromDrag(s, at(ev));
      if (r) useStore.getState().setAoi(r);
    });
    const endDrag = () => { if (dragStart.current) { dragStart.current = null; map.dragPan.enable(); } };
    window.addEventListener("mouseup", endDrag);
    canvas.addEventListener("mouseleave", endDrag);
    map.on("moveend", () => {   // every pan / zoom is part of the search trajectory
      setZoom(map.getZoom());
      const c = map.getCenter(), b = map.getBounds();
      useStore.getState().logView({ lat: +c.lat.toFixed(5), lon: +c.lng.toFixed(5), zoom: +map.getZoom().toFixed(2), bounds: [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map((x) => +x.toFixed(5)) });
    });
    map.on("click", (e) => {
      const st = useStore.getState();
      if (e.originalEvent.shiftKey) return;
      if (st.mode === "pin") { st.setPin({ lat: +e.lngLat.lat.toFixed(5), lon: +e.lngLat.lng.toFixed(5) }); st.setMode("none"); return; }
      const hit = st.overlays.filter((o) => st.selected[o.modality] && o.day === st.day && inQuad(o.corners, e.lngLat.lng, e.lngLat.lat)).sort((a, b) => b.z - a.z)[0];
      if (hit) st.bringToFront(hit.id);
    });
    mapRef.current = map;
    return () => { window.removeEventListener("mouseup", endDrag); map.remove(); mapRef.current = null; setReady(false); };
  }, [config]);

  // ---- cursor: crosshair while Shift is held (drawing) or in pin mode
  useEffect(() => {
    const down = (e: KeyboardEvent) => { if (e.key === "Shift") setShift(true); };
    const up = (e: KeyboardEvent) => { if (e.key === "Shift") setShift(false); };
    const blur = () => setShift(false);
    window.addEventListener("keydown", down); window.addEventListener("keyup", up); window.addEventListener("blur", blur);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); window.removeEventListener("blur", blur); };
  }, []);
  useEffect(() => {
    const map = mapRef.current; if (!map) return;
    map.getCanvas().style.cursor = mode === "pin" || shift ? "crosshair" : "";
  }, [mode, shift]);

  // ---- the effect point, footprints after the verdict, fit
  useEffect(() => {
    const map = mapRef.current; if (!map || !ready || !brief) return;
    // before the verdict the effect is one point; its footprint and its other observations arrive with the reveal
    (map.getSource("effect") as GeoJSONSource).setData(periodsFC(reveal?.effect.track ?? []));
    (map.getSource("effect-marker") as GeoJSONSource).setData(reveal ? markerFC(reveal.effect.track, day) : anchorFC(brief.effect.anchor));
    // the start point stays visible after the verdict, brown, beside the effect's recorded locations (blue)
    (map.getSource("start") as GeoJSONSource).setData(reveal ? anchorFC(brief.effect.anchor) : { type: "FeatureCollection", features: [] });
    const ct = reveal?.cause.track ?? [];
    (map.getSource("cause") as GeoJSONSource).setData(periodsFC(ct));
    (map.getSource("cause-marker") as GeoJSONSource).setData(markerFC(ct, day));
    for (const side of ["effect", "cause"]) {
      map.setFilter(side === "effect" ? OUTLINE_TOP : "cause-fill", dayFilter(day, true));
      map.setFilter(`${side}-solid`, dayFilter(day, true));
      map.setFilter(`${side}-dashed`, dayFilter(day, false));
      map.setLayoutProperty(`${side}-pt-other`, "visibility", reveal ? "visible" : "none");
    }
    if (fittedRef.current !== eventId) {
      fittedRef.current = eventId;
      // jump, do not fitBounds: a fit with padding is silently ignored when the canvas is not laid out yet (first
      // paint of the play screen), which left the map at world zoom and made every drawn area thousands of km wide
      const a = brief.effect.anchor;
      map.jumpTo({ center: [a.lon, a.lat], zoom: 9 });   // ~110 km across on a 1000 px map at mid latitudes
      map.once("idle", () => { map.resize(); map.jumpTo({ center: [a.lon, a.lat], zoom: 9 }); });   // once the layout settled
    }
  }, [brief, eventId, day, reveal, ready]);

  // ---- AOI square and pin
  useEffect(() => {
    const map = mapRef.current; if (!map || !ready) return;
    (map.getSource("aoi") as GeoJSONSource).setData({ type: "FeatureCollection", features: aoi ? [{ type: "Feature", properties: {}, geometry: rect(aoi.lat, aoi.lon, aoi.half_e_m ?? aoi.radius_m, aoi.half_n_m ?? aoi.radius_m) }] : [] });
    (map.getSource("pin") as GeoJSONSource).setData({ type: "FeatureCollection", features: pin ? [{ type: "Feature", properties: {}, geometry: { type: "Point", coordinates: [pin.lon, pin.lat] } }] : [] });
  }, [aoi, pin, brief, ready]);

  // ---- overlays: add / remove / order (only when the set or the z-order changes)
  const orderRef = useRef("");
  useEffect(() => {
    const map = mapRef.current; if (!map || !ready) return;
    const want = new Map(overlays.map((o) => [o.id, o]));
    for (const l of map.getStyle().layers ?? []) {
      if (l.id.startsWith("ovl-") && !want.has(l.id.slice(4))) { map.removeLayer(l.id); map.removeSource("ov-" + l.id.slice(4)); }
    }
    const sorted = [...overlays].sort((a, b) => a.z - b.z);
    let added = false;
    for (const o of sorted) {
      if (!map.getSource("ov-" + o.id)) {
        map.addSource("ov-" + o.id, { type: "image", url: o.image_url, coordinates: o.corners as [[number, number], [number, number], [number, number], [number, number]] });
        map.addLayer({ id: "ovl-" + o.id, type: "raster", source: "ov-" + o.id, paint: { "raster-opacity": o.opacity, "raster-fade-duration": 0 } }, OUTLINE_TOP);
        added = true;
      }
    }
    const order = sorted.map((o) => o.id).join("|");
    if (added || order !== orderRef.current) {
      for (const o of sorted) map.moveLayer("ovl-" + o.id, OUTLINE_TOP);
      orderRef.current = order;
    }
  }, [overlays, ready]);

  // ---- overlays: visibility (cheap, runs on day / tick changes): the day's pictures of the ticked sensors
  useEffect(() => {
    const map = mapRef.current; if (!map || !ready) return;
    for (const o of overlays) {
      if (!map.getLayer("ovl-" + o.id)) continue;
      map.setLayoutProperty("ovl-" + o.id, "visibility", selected[o.modality] && o.day === day ? "visible" : "none");
    }
  }, [overlays, selected, day, ready]);

  const shown = overlays.filter((o: Overlay) => selected[o.modality] && o.day === day).length;
  return (
    <div className="absolute inset-0 select-none" data-testid="map" data-overlays={shown} data-zoom={zoom.toFixed(1)}>
      <div ref={el} className="w-full h-full" />
      {<div className="glass absolute top-3 left-12 rounded-lg px-2.5 py-1.5 text-[11px] z-10 pointer-events-none max-w-[34%] whitespace-nowrap overflow-hidden text-ellipsis"
        title="Right-click and drag anywhere on the map (or hold Shift and drag) to draw the area you want pictures of, any rectangle. Draw again to replace it." style={{ color: mode === "pin" ? "var(--act)" : "var(--fg-dim)" }} data-testid="map-hint">
        {mode === "pin" ? "click on the map where the cause was" : <>right-drag <span style={{ color: "var(--fg-faint)" }}>(or <span className="kbd">⇧ Shift</span> + drag)</span>: draw the area{reveal ? " to review" : ""}{aoi ? ` · ${((aoi.half_e_m ?? aoi.radius_m) / 500).toFixed((aoi.half_e_m ?? aoi.radius_m) >= 5000 ? 0 : 1)} × ${((aoi.half_n_m ?? aoi.radius_m) / 500).toFixed((aoi.half_n_m ?? aoi.radius_m) >= 5000 ? 0 : 1)} km` : " you want pictures of"}</>}
      </div>}
    </div>);
}
