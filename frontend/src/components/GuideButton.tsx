import { useEffect } from "react";
import { useStore } from "../store";

/** The search guide, verbatim as written (shown while the (i) button is hovered). */
const GUIDE = `General

You start at a place and day where the effect was observed. The cause is usually somewhere nearby, earlier or on the same day. Search outward in space and back in time.
Answer with one point on the cause itself, not on the effect, and one day. Give a date range only when your images bracket the event, for example the last image before and the first image after.
Zoom in before you place the pin. A pin placed on a wide image can be off by kilometres.
Some imagery is corrupt (black areas, heavy cloud, stripes). If so, try a nearby day or another modality. Radar sees through clouds and smoke.

Oil slick

Slicks show up as dark streaks in radar, usually easy to trace.
Ship vs platform: check other days. A slick that reappears in the same place, starting from a fixed bright point, comes from a platform. A streak seen on one day only, with a bright moving dot at its end, comes from a ship. You can check whether it's moving by looking at imagery from different days.
Ship: where and when. Pin the ship at the head of the streak, on the slick's day.
Platform: where and when. Pin the platform, which can be up to two weeks before or after the slick.

Smoke / haze

Trace the smoke back to its source across space and time in low-resolution imagery (MODIS/VIIRS).
Volcanoes are often hidden by their own cloud. Radar shows the cone. Pin the vent, on the day the plume is strongest at its source.
Fires can be 100 km or more upwind. Pin the burning area (active fire, smoke origin).
Forest clearing

The cause is at the clearing itself.
Landslides are fresh: narrow streaks down a slope, best seen in high-resolution imagery. Pin the scar. Bracket the date between the last image with intact forest and the first with the scar.
Wildfires leave clearings that last for years. The fire can be 3–5 years before the effect day. Find it with a binary search in time: halve the gap between "forest intact" and "burn scar present" until the bracket is tight. Pin the burn scar.

Road traffic disruption

Landslides look like the forest-clearing ones: small streaks that need high-resolution imagery. Pin the debris on or next to the road, in the days before the effect.
Wildfires leave smoke plumes that are easier to see and trace, and the fire may be tens of km from the road. Pin the fire, on the day you see it burning.

Sediment plume

Trace the plume to its river mouth, which can be 100 km or more along the coast. Radar helps locate candidate river mouths.
Where and when: pin a point on the river channel just upstream of the mouth, not in the plume. The day is the high-flow period, usually a few days before the effect.

Ship traffic disruption

Drought / water shortage is seasonal. Compare with the same season in earlier years; a drought looks browner and drier in RGB, with exposed banks and a narrower channel.
Where: the same channel stretch where the traffic was disrupted. Cause and effect are in the same place.
When: the shortage lasts weeks to months. Pick a day in that period when the water looks lowest, close to the effect day.
River flood: radar shows more water in and around the banks.
Where: the flooded stretch of the river at or near the disrupted waterway.
When: the day the water is highest.
Fog shows as dense, low cloud over the water on or near the effect day. Rule out drought and flood first. A clue: an open coast, harbour or wide estuary rather than a narrow channel points to fog.
Where: the fog over the water near the effect.
When: before or at the effect day.

Water inundation

Dam: a reservoir that is absent in older imagery and present later; it fills over years.
Where: the dam wall, at the downstream end of the new lake.
When: the year it filled. Bracket it between the last image without the lake and the first with it.
Glacial lake outburst: look upstream for a glacial lake that was full and is then drained. Sudden appearance of icy debris can be another clue. Often tiny and requires high-res imagery or radar.
Where: the lake.
When: bracket between the last image with the lake full and the first with it empty. Outbursts are sudden.
Snowmelt: snow on the mountains upstream that disappears in spring or early summer in the weeks before the flood.
Where: the snow-covered high ground in the catchment that drains toward the flood.
When: the period when most of the snow went.
Rain storm / cyclone: storm clouds over the catchment, usually a few days to a week before the flood.
Where: the storm over the catchment upstream of the flood.
When: the day the storm covers the area.
How to decide: first check for a new lake (dam) or a glacier/glacial lake (outburst). If neither, compare snow cover about 6 weeks and 1 week before the flood: snow going means snowmelt, otherwise rain storm.

Drifting iceberg

Track the berg back in time: it keeps its shape for months. Step back in growing gaps (1 week, 2 weeks, 1 month, …), centring each image on where you last saw it. Bergs can travel for many months and hundreds of km. SAR is very useful here to see through clouds or during polar nights.
Where: the spot on the ice-shelf or glacier front where it broke off (a matching notch).
When: bracket between the last image with the notch filled and the first with it empty.`;

/** The (i) button: a click opens the search guide, exactly as written; Esc, the × or a click outside closes it.
 * Opening and closing are logged during a case (show_guide, with how long it stayed open). */
export default function GuideButton({ title, className = "" }: { title: string; className?: string }) {
  const show = useStore((s) => s.showGuide);
  const setShow = useStore((s) => s.setShowGuide);
  useEffect(() => {
    if (!show) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setShow(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [show, setShow]);
  return (
    <>
      <button className={`btn btn-ghost rounded-full w-7 h-7 p-0 font-serif italic ${className}`} onClick={() => setShow(true)} title={title} data-testid="info-btn">i</button>
      {show && (
        <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center" onClick={() => setShow(false)} data-testid="guide">
          <div className="fade-in relative rounded-2xl w-[780px] max-w-[94vw] max-h-[85vh] overflow-auto p-6 text-sm" style={{ background: "var(--bg-1)", border: "1px solid var(--line-strong)", boxShadow: "0 30px 80px rgba(0,0,0,.6)", color: "var(--fg)" }} onClick={(e) => e.stopPropagation()}>
            <button className="btn btn-ghost absolute top-3 right-3 px-2 py-0.5" onClick={() => setShow(false)} aria-label="close" data-testid="guide-close">×</button>
            <div className="whitespace-pre-wrap leading-relaxed pr-8">{GUIDE}</div>
          </div>
        </div>)}
    </>);
}
