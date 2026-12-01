import { test, expect } from "@playwright/test";

// open a pair, make two requests, answer, reveal (task.md §6)
test("play one pair end to end", async ({ page }) => {
  await page.addInitScript(() => { localStorage.removeItem("geoseek_session"); localStorage.setItem("geoseek_welcomed", "1"); });
  await page.goto("/");
  await page.getByTestId("name-input").fill("Smoke Tester"); await page.getByTestId("name-save").click();
  await expect(page.getByTestId("name-gate")).toHaveCount(0);
  await page.goto("/#/play/hms_2018036596_2");
  await expect(page.getByTestId("brief")).toContainText("A plume of smoke was spotted");
  await expect(page.getByTestId("brief")).toContainText("seen at the blue dot on the effect day");   // one point, one day; no date before the verdict
  await expect(page.getByTestId("brief")).not.toContainText("Utah");
  await expect(page.getByTestId("map")).toBeVisible();
  await expect(page.getByTestId("requestbar")).toBeVisible();
  await expect(page.getByTestId("request")).toBeDisabled();   // nothing ticked yet: every sensor starts unticked
  for (const m of ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]) await expect(page.getByTestId(`mod-${m}`)).not.toBeChecked();

  // request 1: sentinel2_rgb on the seeded square (10 km on the effect point), 2018-09-10 -> the existing frame (acceptance 2)
  await page.getByTestId("mod-sentinel2_rgb").check();
  await expect(page.getByTestId("request")).toBeEnabled();
  await page.getByTestId("day-input").fill("-3");   // 2018-09-10: days are counted from the effect day
  await page.getByTestId("request").click();
  await expect(page.getByTestId("counter")).toContainText("1");
  await expect(page.getByTestId("status-sentinel2_rgb")).toContainText("fetched");
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "1");

  // request 2: modis on the effect day; sentinel2 stays ticked but is fetched for another day, so only modis is asked
  await page.getByTestId("mod-modis").check();
  await page.getByTestId("day-input").fill("0");
  await page.getByTestId("brief").click();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("counter")).toContainText("2");   // modis only: sentinel2 has no scene on 09-13, so it is not asked
  await expect(page.getByTestId("error")).toContainText("no scene");
  // the map shows the day's pictures of the ticked sensors; unticking modis hides it without a request
  await page.getByTestId("mod-modis").uncheck();
  await expect(page.getByTestId("counter")).toContainText("2");
  await page.getByTestId("mod-modis").check();
  await expect(page.getByTestId("daybadge")).toContainText("effect day");
  await expect(page.getByTestId("daybadge")).not.toContainText("2018");   // no date before the verdict
  await expect(page.getByTestId("daybadge")).toContainText("effect day");

  // answer: cause, pin (required), days; reveal
  await page.getByTestId("opt-wildfire_agricultural_burning").check();
  await expect(page.getByTestId("reveal")).toBeDisabled();                       // no pin yet
  await expect(page.getByTestId("confirm-hint")).toContainText("pin the cause");
  await page.getByTestId("answer-day").fill("-2");   // 2018-09-11
  await page.getByTestId("pin").click();
  await page.getByTestId("map").click({ position: { x: 400, y: 300 } });
  await expect(page.getByTestId("reveal")).toBeDisabled();                       // and a confidence
  await page.getByTestId("conf-7").click();
  await expect(page.getByTestId("reveal")).toBeEnabled();
  await page.getByTestId("reveal").click();
  await expect(page.getByTestId("score")).toContainText("correct");
  await expect(page.getByTestId("reveal-panel")).toContainText("human verdict");
  await expect(page.getByTestId("reveal-panel")).toContainText("source");

  // next pair: zero state, whatever this case left ticked
  await page.getByTestId("next").click();
  await expect(page.getByTestId("counter")).toContainText("0");
  for (const m of ["modis", "viirs", "sentinel2_rgb", "sentinel1_sar", "landsat_rgb"]) await expect(page.getByTestId(`mod-${m}`)).not.toBeChecked();
  await expect(page.getByTestId("request")).toBeDisabled();
  const sid = await page.evaluate(() => localStorage.getItem("geoseek_session"));
  const log = (await (await page.request.get(`/api/session/${sid}/export`)).text()).trim().split("\n").map((l) => JSON.parse(l));
  const starts = log.filter((d: { action: string }) => d.action === "open_state");
  expect(starts.at(-1).args.selected).toEqual([]);                                   // the zero state is what is recorded

  // next, same class: another case of the effect class of the case on screen
  const rows = (await (await page.request.get("/api/records")).json()).rows as { code: string; effect_class: string }[];
  const classOf = (c: string) => rows.find((r) => r.code === c)?.effect_class;
  const before = await page.locator('[title="case code"]').innerText();
  await page.getByTestId("next-same").click();
  await expect(page.locator('[title="case code"]')).not.toHaveText(before);
  expect(classOf(await page.locator('[title="case code"]').innerText())).toBe(classOf(before));
});
