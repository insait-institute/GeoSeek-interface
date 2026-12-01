import { test, expect } from "@playwright/test";

// Every button, key and option in the app, once. Uses the smoke pair with cached MODIS/VIIRS so it is fast.
test("every control on both screens", async ({ page }) => {
  await page.addInitScript(() => { localStorage.removeItem("geoseek_session"); localStorage.setItem("geoseek_welcomed", "1"); });
  await page.goto("/");
  await expect(page.getByTestId("session-box")).toContainText(/session \d{8}-\d{6}-[0-9a-f]{6}/);
  const sid = await page.evaluate(() => localStorage.getItem("geoseek_session"));
  expect(sid).toMatch(/^\d{8}-/);
  await page.addInitScript((s) => localStorage.setItem("geoseek_session", s as string), sid);   // keep one session across reloads
  // no name, no play: the gate shows, random is disabled; naming lifts it
  await expect(page.getByTestId("name-gate")).toBeVisible();
  await expect(page.getByTestId("random")).toBeDisabled();
  await page.getByTestId("name-input").fill("Controls Tester"); await page.getByTestId("name-input").press("Enter");
  await expect(page.getByTestId("name-gate")).toHaveCount(0);
  await expect(page.getByTestId("random")).toBeEnabled();

  // ---- list page: every filter, open, random, new session
  const nAll = (await (await page.request.get("/api/records")).json()).rows.length;
  await expect(page.getByText(new RegExp(`^${nAll} records`))).toBeVisible();   // every case; no split / type filter exists
  await expect(page.getByLabel("split")).toHaveCount(0);
  await expect(page.getByLabel("data type")).toHaveCount(0);
  for (const [label, value, expectCount] of [["played", "unplayed", /^\d+ records/]] as const) {
    await page.getByLabel(label).selectOption(value as string);
    await expect(page.getByText(expectCount)).toBeVisible();
    await page.getByLabel(label).selectOption("");
  }
  await page.getByLabel("effect class").selectOption("drifting_iceberg");
  const nIce = (await (await page.request.get("/api/records?effect_class=drifting_iceberg")).json()).rows.length;
  await expect(page.getByText(new RegExp(`^${nIce} records`))).toBeVisible();
  await page.getByLabel("effect class").selectOption("");
  const hmsCode = (await (await page.request.get("/api/code/hms_2018036596_2")).json()).code;
  await page.locator("tr", { hasText: hmsCode }).getByRole("button", { name: "open" }).click();
  await expect(page.getByTestId("brief")).toContainText("plume of smoke");

  // ---- play header: ← list, (i), skip/next exist
  await page.getByRole("button", { name: "← list" }).click();
  await expect(page.getByTestId("random")).toBeVisible();
  await page.goto("/#/play/hms_2018036596_2");
  await page.getByTestId("info-btn").click(); await expect(page.getByTestId("guide")).toBeVisible();
  await page.getByTestId("guide-close").click(); await expect(page.getByTestId("guide")).toHaveCount(0);

  // ---- sensor bar: every sensor starts unticked; keys 1-5 tick; status under each sensor
  for (const m of ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]) await expect(page.getByTestId(`mod-${m}`)).not.toBeChecked();
  await expect(page.getByTestId("request")).toBeDisabled();
  await page.getByTestId("brief").click();
  for (const k of ["1", "2"]) await page.keyboard.press(k);                                   // tick MODIS and VIIRS
  await expect(page.getByTestId("mod-modis")).toBeChecked();
  await expect(page.getByTestId("mod-viirs")).toBeChecked();
  await expect(page.getByTestId("mod-sentinel2_rgb")).not.toBeChecked();
  await expect(page.getByTestId("status-modis")).toContainText("scene");
  await expect(page.getByTestId("status-viirs")).toContainText("scene");
  await expect(page.getByTestId("request")).toBeEnabled();

  // ---- time: keys, badge arrows, slider, date box, the effect-day mark and jump
  // before the verdict days are labels counted from the effect day: "effect day", "day -1", "day +30"; never a date
  const dayText = async () => (await page.getByTestId("daybadge").innerText()).match(/effect day|day [+-]\d+/)![0];
  await expect(page.getByTestId("daybadge")).not.toContainText(/\d{4}-\d{2}-\d{2}/);
  expect(await dayText()).toBe("effect day");
  await expect(page.getByTestId("effect-day-mark")).toBeVisible();
  await page.keyboard.press("ArrowLeft"); expect(await dayText()).toBe("day -1");
  await expect(page.getByTestId("daybadge")).not.toContainText("effect day");
  await page.getByTitle("next day (→)").click(); expect(await dayText()).toBe("effect day");
  await page.getByTitle("previous day (←)").click(); expect(await dayText()).toBe("day -1");
  await page.getByTestId("day-input").fill("-3"); expect(await dayText()).toBe("day -3");
  await page.getByTestId("day-slider").focus(); await page.keyboard.press("End"); expect(await dayText()).toBe("day +30");  // scrubber end: effect day + 30
  await page.getByTestId("to-effect-day").click(); expect(await dayText()).toBe("effect day");
  await expect(page.locator("[data-testid=scrubber] [data-got]").first()).toBeVisible();   // ticks drawn for the ticked sensors (red until fetched)
  // ---- timeline: zoom in / out changes the span; clicking a sensor's row lands on one of its scene days; prev / next scene
  const num = (s: string) => (s.trim() === "effect day" ? 0 : Number(s.replace("day", "").trim()));
  const spanDays = async () => { const [a, b] = (await page.getByTestId("span").innerText()).split(" → "); return num(b) - num(a); };
  const span0 = await spanDays();
  await page.getByTestId("zoom-in").click(); await expect.poll(spanDays, { message: "zoom in shrinks the span" }).toBeLessThan(span0);
  await page.getByTestId("zoom-out").click(); await page.getByTestId("zoom-out").click(); await expect.poll(spanDays).toBeGreaterThan(span0);
  await page.getByTestId("to-effect-day").click();
  const row = page.getByTestId("tick-row").first();
  const label = (t: string) => (t.match(/^(effect day|day [+-]\d+)/) ?? [""])[0];
  const tickDays = await row.locator("[data-got]").evaluateAll((els) => els.map((e) => (e.getAttribute("title") ?? "").match(/^(effect day|day [+-]\d+)/)?.[0] ?? ""));
  const rb = (await row.boundingBox())!;
  await row.click({ position: { x: rb.width * 0.3, y: rb.height / 2 } });
  expect(tickDays).toContain(await dayText());                                           // never a day without a scene
  await page.getByTestId("next-scene").click(); expect(tickDays.concat(await page.locator("[data-testid=tick-row] [data-got]").evaluateAll((els) => els.map((e) => (e.getAttribute("title") ?? "").match(/^(effect day|day [+-]\d+)/)?.[0] ?? "")))).toContain(await dayText()); void label;
  await page.getByTestId("prev-scene").click();
  await page.getByTestId("fetched-only").check(); await page.getByTestId("fetched-only").uncheck();
  await page.getByTestId("day-input").fill("0"); expect(await dayText()).toBe("effect day");   // any exact day still reachable, by its number

  // ---- requests: Enter sends one per ticked sensor (modis + viirs); a repeat on the same day asks nothing again
  await page.getByTestId("brief").click(); await page.keyboard.press("Enter");
  await expect(page.getByTestId("counter")).toContainText("2");
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "2");
  await expect(page.getByTestId("status-modis")).toContainText("fetched");
  await page.getByTestId("brief").click(); await page.keyboard.press("Enter");
  await expect(page.getByTestId("error")).toContainText("already fetched");
  await page.getByTestId("error").getByText("dismiss").click();
  await expect(page.getByTestId("counter")).toContainText("2");

  // ---- sensor bar: name brings to front (ring), unticking hides without a request
  const bar = page.getByTestId("requestbar");
  await bar.getByText("Low-res daily A", { exact: true }).click();
  await expect(bar.locator("label").filter({ hasText: "Low-res daily A" })).toHaveCSS("box-shadow", /rgb/);
  await expect(bar.locator("label").filter({ hasText: "Low-res daily A" })).toContainText("1/1");
  await page.getByTestId("mod-viirs").uncheck();
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "1");
  await expect(page.getByTestId("counter")).toContainText("2");
  await page.getByTestId("mod-viirs").check();
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "2");

  // ---- day-driven display: another day shows nothing
  await page.getByTestId("brief").click(); await page.keyboard.press("ArrowLeft");
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "0");
  await page.getByTestId("brief").click(); await page.keyboard.press("ArrowRight");
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "2");

  // ---- map: Shift + drag draws the square, pin by clicking, click an image to bring it to front
  await expect(page.getByTestId("map-hint")).toContainText("Shift");
  const box = (await page.getByTestId("map").boundingBox())!;
  await page.keyboard.down("Shift");
  await page.mouse.move(box.x + 300, box.y + 300); await page.mouse.down();
  await page.mouse.move(box.x + 360, box.y + 350, { steps: 5 }); await page.mouse.up();
  await page.keyboard.up("Shift");
  await expect(page.getByTestId("map-hint")).toContainText(/\d+(\.\d)? × \d+(\.\d)? km/);   // a rectangle: width × height
  // right-drag draws too (mouse-only play), and the right button never rotates the map
  await page.mouse.move(box.x + 320, box.y + 320); await page.mouse.down({ button: "right" });
  await page.mouse.move(box.x + 420, box.y + 360, { steps: 5 }); await page.mouse.up({ button: "right" });
  await expect(page.getByTestId("map-hint")).toContainText(/\d+(\.\d)? × \d+(\.\d)? km/);
  await page.getByTestId("pin").click();
  await expect(page.getByTestId("map-hint")).toContainText("click on the map");
  await page.getByTestId("map").click({ position: { x: 530, y: 400 } });
  await expect(page.getByTestId("answer-panel")).toContainText("pin placed");   // no coordinates on screen before the verdict
  await page.getByTestId("map").click({ position: { x: 530, y: 400 } });                       // no mode: focuses the top image

  // ---- answer: option, days follow the map / typed days / start-end = this day / follow again, confirm needs a pin
  await page.getByTestId("opt-wildfire_agricultural_burning").check();
  await expect(page.getByTestId("answer-day-text")).toContainText("the day shown on the map");
  await page.getByTestId("answer-day").fill("-4");
  await page.getByTestId("answer-day-to").fill("-1");
  await expect(page.getByTestId("answer-when")).toContainText("4 days");
  await expect(page.getByTestId("answer-window")).toBeVisible();                                 // the amber band on the timeline
  await page.getByTestId("follow-map").click();
  await expect(page.getByTestId("answer-day-text")).toContainText("the day shown on the map");
  await page.getByTestId("start-map-day").click(); await page.getByTestId("brief").click(); await page.keyboard.press("ArrowRight"); await page.getByTestId("end-map-day").click();
  await expect(page.getByTestId("answer-when")).toContainText("2 days");
  await page.getByTestId("follow-map").click();
  // double-click the timeline, slide, click: sets the days
  const strip = (await page.getByTestId("scrubber-strip").boundingBox())!;
  await page.mouse.dblclick(strip.x + strip.width * 0.5, strip.y + strip.height / 2);
  await expect(page.getByTestId("window-hint")).toBeVisible();
  await page.mouse.move(strip.x + strip.width * 0.6, strip.y + strip.height / 2, { steps: 4 });
  await page.mouse.click(strip.x + strip.width * 0.6, strip.y + strip.height / 2);
  await expect(page.getByTestId("window-hint")).toHaveCount(0);
  await expect(page.getByTestId("answer-when")).toContainText(/\d+ days/);
  await page.getByTestId("follow-map").click();
  // "cannot tell" needs no pin; a real cause does
  await page.getByTestId("opt-cannot_tell").check();
  await expect(page.getByTestId("answer-panel")).toContainText("no pin needed");
  await expect(page.getByTestId("reveal")).toBeDisabled();                                      // a confidence is needed too
  await expect(page.getByTestId("confirm-hint")).toContainText("how sure");
  await page.getByTestId("conf-7").click();
  await expect(page.getByTestId("reveal")).toBeEnabled();
  await page.getByTestId("opt-wildfire_agricultural_burning").check();
  await expect(page.getByTestId("reveal")).toBeEnabled();                                       // the pin from above is still there
  await page.getByTestId("reveal").click();
  await expect(page.getByTestId("score")).toContainText("correct");
  await expect(page.getByTestId("reveal-panel")).toContainText("human verdict");
  await expect(page.getByTestId("reveal-panel")).toContainText("you: cause right");   // pin at the map centre: partly right
  // ---- review: the canvas works the same after the verdict: Shift-drag draws a new area, the bar fetches for review
  const hintBefore = await page.getByTestId("map-hint").innerText();
  await page.keyboard.down("Shift");
  await page.mouse.move(box.x + 200, box.y + 200); await page.mouse.down();
  await page.mouse.move(box.x + 330, box.y + 280, { steps: 5 }); await page.mouse.up();
  await page.keyboard.up("Shift");
  await expect(page.getByTestId("map-hint")).toContainText("to review");
  expect(await page.getByTestId("map-hint").innerText()).not.toBe(hintBefore);                   // a new size
  await expect(page.getByTestId("request")).toContainText("fetch for review");
  // the review fetch on the bigger area really happens: a new picture, the counter unchanged, a review_image line
  const shownBefore = Number(await page.getByTestId("map").getAttribute("data-overlays"));
  const countBefore = Number((await page.getByTestId("counter").innerText()).replace(/\D/g, ""));
  await page.getByTestId("day-input").fill("2018-09-10");                 // after the verdict real dates are back
  await expect(page.getByTestId("daybadge")).toContainText("2018-09-10");   // the typed day applied before requesting
  await page.getByTestId("mod-sentinel2_rgb").check();
  await page.getByTestId("request").click();
  await expect(page.getByTestId("status-sentinel2_rgb")).toContainText("fetched", { timeout: 60_000 });
  await expect.poll(async () => Number(await page.getByTestId("map").getAttribute("data-overlays"))).toBeGreaterThan(shownBefore);
  expect(Number((await page.getByTestId("counter").innerText()).replace(/\D/g, ""))).toBe(countBefore);   // not counted
  const sidNow = await page.evaluate(() => localStorage.getItem("geoseek_session"));
  const log = await (await page.request.get(`/api/session/${sidNow}/export`)).text();
  expect(log).toContain('"review_image"');

  // ---- reveal: source link; red window on scrubber
  expect(await page.getByRole("link", { name: "source" }).getAttribute("href")).toMatch(/^https?:/);
  await expect(page.locator("[data-testid=scrubber] .bg-red-500\\/25")).toBeVisible();

  // ---- resume: reload brings the revealed pair back; N goes to the next pair
  await page.reload();
  await expect(page.getByTestId("reveal-panel")).toBeVisible();
  await page.getByTestId("brief").click(); await page.keyboard.press("n");
  await expect.poll(() => page.url()).not.toContain(hmsCode);   // a different pair opened
  await page.getByRole("button", { name: "skip" }).click();
  await expect(page.getByTestId("brief")).toBeVisible();

  // ---- error banner dismiss (force an error: request with no sensor ticked)
  for (const m of ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]) if (await page.getByTestId(`mod-${m}`).isChecked()) await page.getByTestId(`mod-${m}`).uncheck();
  await page.getByTestId("brief").click(); await page.keyboard.press("Enter");
  await expect(page.getByTestId("error")).toContainText("tick at least one sensor");
  await page.getByTestId("error").getByText("dismiss").click();
  await expect(page.getByTestId("error")).toHaveCount(0);
});
