import type { Modality } from "./api";

/** Plain-language facts about each sensor, for people who have never heard of them. */
export interface SensorHelp {
  name: string;        // the label people see, e.g. "Daily low-res photo"
  tech: string;        // the technical name, shown small: "MODIS"
  short: string;       // for the layer bar and tick rows
  what: string;        // one line: what kind of picture it takes
  sharpness: string;   // what you can make out
  revisit: string;     // how often it passes
  where: string;       // where it works
  blockedBy: string;   // what ruins the picture
  goodFor: string;     // typical use in this game
  caption: string;     // the short line under the sensor in the request panel
}

export const SENSORS: Record<Modality, SensorHelp> = {
  modis: {
    name: "Daily low-res photo", tech: "MODIS", short: "Low-res daily A", what: "a wide daily colour photo of the whole Earth, like a weather-satellite view",
    sharpness: "coarse: one pixel is 250 m, so you see regions, not objects", revisit: "every day since 2000",
    where: "everywhere, land and sea", blockedBy: "cloud (you see the cloud instead); dark in polar winter",
    goodFor: "big things: smoke plumes, dust, floods over whole valleys, snow cover, fog banks",
    caption: "wide daily view · coarse · everywhere · clouds show as white",
  },
  viirs: {
    name: "Daily low-res photo", tech: "VIIRS", short: "Low-res daily B", what: "the same kind of wide daily colour photo, from a newer satellite",
    sharpness: "coarse: 250 m per pixel", revisit: "every day since 2018",
    where: "everywhere, land and sea", blockedBy: "cloud; dark in polar winter",
    goodFor: "the same as the other daily low-res photo; a second look on the same day",
    caption: "wide daily view · coarse · everywhere · since 2018",
  },
  sentinel2_rgb: {
    name: "High-res photo", tech: "Sentinel-2", short: "High-res photo", what: "a sharp colour photo, close to what you would see from a plane",
    sharpness: "sharp: 10 m per pixel, you can see fields, roads, rivers, burn scars, a dam",
    revisit: "about every 5 days since late 2015", where: "land and coasts only: it does not photograph the open sea",
    blockedBy: "cloud: a cloudy day shows cloud, not the ground", goodFor: "seeing exactly what happened on the ground",
    caption: "sharp photo · every ~5 days · land & coasts only · needs clear sky",
  },
  sentinel1_sar: {
    name: "Radar", tech: "Sentinel-1", short: "Radar", what: "a radar image: grey, not a photo. It measures roughness, not colour",
    sharpness: "sharp: 10 m per pixel", revisit: "about every 6 days since 2015",
    where: "everywhere, including the open sea", blockedBy: "nothing: it works through cloud and at night",
    goodFor: "water (floods look black), oil slicks (dark streaks), ships (bright dots), ice; hard to read on land",
    caption: "radar · every ~6 days · works through cloud & at night · water looks dark",
  },
  landsat_rgb: {
    name: "Medium-res photo", tech: "Landsat", short: "Medium-res photo", what: "a colour photo a bit less sharp than the high-res one",
    sharpness: "medium: 30 m per pixel", revisit: "about every 8 days since 2013",
    where: "land and coasts only", blockedBy: "cloud", goodFor: "a second sharp look when the high-res photo has no pass or is cloudy",
    caption: "photo · every ~8 days · land & coasts only · needs clear sky",
  },
};

export const STEPS = [
  ["Look", "You are told what was seen from space (the effect), where (the blue dot) and when (the blue mark on the timeline, \"day 0\"; days are counted from it, and no date or coordinate is shown until your verdict). Names and places were removed on purpose; that one point and one day are all you get."],
  ["Request pictures", "Right-click and drag on the map (or hold Shift and drag) to draw the area you want pictures of, any rectangle. Pick a day on the timeline. Tick the sensors you want in the bar at the bottom and press request (Enter): one picture per ticked sensor, of that square, on that day. Pictures land on the map where they belong. The fewer requests you need, the better."],
  ["Move in space and time", "Step through days with ← → to see before and after; draw a new square to look nearby or upstream. Think about the physics: smoke drifts from a fire, flood water comes from upstream, an oil streak trails a ship."],
  ["Answer", "Choose the cause from the list, pin it on the map (required, unless you pick \"cannot tell\"), and say when it happened: the day shown on the map, or a window of days. Confirm: you are told what it really was, how far your pin was, and how far off your days were."],
] as const;

/** "Daily low-res photo (MODIS)" */
export const fullName = (m: Modality) => `${SENSORS[m].name} (${SENSORS[m].tech})`;
