import { test, expect, type Page } from "@playwright/test";
import fs from "fs";

const API = process.env.API_URL ?? (process.env.BASE_URL ?? "http://127.0.0.1:5173");

async function playHms(page: Page, pin = true) {
  await page.goto("/#/play/hms_2018036596_2");
  await expect(page.getByTestId("brief")).toContainText("A plume of smoke was spotted");
  await page.getByTestId("mod-modis").check();   // every sensor starts unticked
  await expect(page.getByTestId("request")).toBeEnabled();
  await expect(page.getByTestId("status-modis")).toContainText("scene");
  await page.getByTestId("request").click();
  await expect(page.getByTestId("counter")).toContainText("1");
  await expect(page.getByTestId("map")).toHaveAttribute("data-overlays", "1");
  await expect(page.getByTestId("status-modis")).toContainText("fetched");
  await expect(page.getByTestId("daybadge")).toContainText("1 picture this day");
  await page.getByTestId("opt-wildfire_agricultural_burning").check();
  if (pin) { await page.getByTestId("pin").click(); await page.getByTestId("map").click({ position: { x: 530, y: 400 } }); }
  await page.getByTestId("conf-7").click();
  await page.getByTestId("reveal").click();
  await expect(page.getByTestId("score")).toContainText("correct");
  await expect(page.getByTestId("pair-stats")).toContainText("you: cause right");   // the pin lands off the footprint
  await expect(page.getByTestId("pair-stats")).toContainText("this case, all players");
}

test("the whole journey: play, progress, benchmark, two players, export/import", async ({ browser }) => {
  const ctx = await browser.newContext({ acceptDownloads: true });
  const page = await ctx.newPage();
  await page.addInitScript(() => localStorage.removeItem("geoseek_session"));
  await page.goto("/");
  // first visit: the introduction shows once; "Start playing" dismisses it and it stays dismissed on reload
  await expect(page.getByTestId("welcome")).toContainText("find what caused it, where, and when");
  await page.getByTestId("welcome-start").click();
  await expect(page.getByTestId("welcome")).toHaveCount(0);
  await page.reload();
  await expect(page.getByTestId("random")).toBeVisible();
  await expect(page.getByTestId("welcome")).toHaveCount(0);
  // the name is required before anything can be opened
  await expect(page.getByTestId("name-gate")).toBeVisible();
  await page.getByTestId("name-input").fill("E2E Tester"); await page.getByTestId("name-save").click();
  await expect(page.getByTestId("import-note")).toContainText("votes go to E2E Tester");
  await page.getByTestId("intro-btn").click(); await expect(page.getByTestId("welcome")).toBeVisible(); await page.keyboard.press("Escape");
  // list and filters
  const nClean = (await (await page.request.get("/api/records")).json()).rows.length;
  await expect(page.getByText(new RegExp(`^${nClean} records`))).toBeVisible();
  await page.getByLabel("effect class").selectOption("oil_slick");
  const nOil = (await (await page.request.get("/api/records?effect_class=oil_slick")).json()).rows.length;
  await expect(page.getByText(new RegExp(`^${nOil} records`))).toBeVisible();
  await expect(page.getByLabel("cause class")).toHaveCount(0);   // never offered: it would spoil the answer
  await page.getByLabel("effect class").selectOption("");
  // the (i) button opens the search guide; Esc closes it
  await page.getByTestId("info-btn").click();
  await expect(page.getByTestId("guide")).toContainText("Drifting iceberg");
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("guide")).toHaveCount(0);
  // random unplayed opens a pair; "← list" returns
  await page.getByTestId("random").click();
  await expect(page.getByTestId("brief")).toBeVisible();
  await page.getByRole("button", { name: "← list" }).click();
  // play the smoke pair for real (keep the init script from wiping the session: it only runs at navigation, same session id persists via localStorage set by the app)
  await page.evaluate(() => sessionStorage.setItem("x", "1"));
  const sid = await page.evaluate(() => localStorage.getItem("geoseek_session"));
  await page.addInitScript((s) => localStorage.setItem("geoseek_session", s as string), sid);
  await playHms(page);
  const vote = JSON.parse((await (await page.request.get(`${API}/api/session/${sid}`)).text()));
  expect(vote.name).toBe("E2E Tester");
  // retry: a second attempt that is personal only; the global tries stay
  const triesB4 = (await (await page.request.get(`${API}/api/stats`)).json()).pairs["hms_2018036596_2"].tries;
  await page.getByTestId("retry").click();
  await expect(page.getByTestId("request")).toBeVisible();
  await expect(page.getByTestId("counter")).toContainText("0");
  await expect(page.getByTestId("mod-modis")).not.toBeChecked();              // a retry starts from zero state too
  await page.getByTestId("mod-modis").check();
  await page.getByTestId("request").click();                                  // one cached MODIS request on the retry
  await expect(page.getByTestId("counter")).toContainText("1");
  await page.getByTestId("opt-wildfire_agricultural_burning").check();
  await page.getByTestId("pin").click(); await page.getByTestId("map").click({ position: { x: 530, y: 400 } });   // a pin is required to confirm
  await page.getByTestId("conf-7").click();
  await page.getByTestId("reveal").click();
  await expect(page.getByTestId("reveal-panel")).toContainText("attempt 2");
  await expect(page.getByTestId("reveal-panel")).toContainText("retry · practice only");
  expect((await (await page.request.get(`${API}/api/stats`)).json()).pairs["hms_2018036596_2"].tries).toBe(triesB4);
  // skip logs once and moves on
  await page.goto("/#/play/nic_a68");
  await expect(page.getByTestId("brief")).toContainText("iceberg");
  await page.getByRole("button", { name: "skip" }).click();
  await expect.poll(() => page.url()).not.toContain((await (await page.request.get("/api/code/nic_a68")).json()).code);   // moved on to another pair
  const log1 = await (await page.request.get(`${API}/api/session/${sid}/export`)).text();
  expect(log1.split("\n").filter((l) => l.includes('"skip"')).length).toBe(1);
  // the list shows my result and the benchmark columns
  await page.getByRole("button", { name: "← list" }).click();
  await expect(page.getByTestId("mine")).toContainText("tries2solved0partly2guessed0retries1skipped1");
  await page.getByTestId("history-toggle").click();
  await expect(page.getByTestId("history")).toContainText("retry");
  await expect(page.getByTestId("history").locator("tbody tr")).toHaveCount(3);   // attempt 1, attempt 2, the skip
  const hmsCode = (await (await page.request.get("/api/code/hms_2018036596_2")).json()).code;
  const row = page.locator("table").last().locator("tr", { hasText: hmsCode }).first();
  await expect(row).toContainText("cause ✓ only");
  await expect(row).toContainText("✓");          // benchmark: ever solved
  await expect(page.getByTestId("overall")).toContainText("cases tried");
  // export
  const [dl] = await Promise.all([page.waitForEvent("download"), page.getByText("export progress").click()]);
  const file = await dl.path();
  const lines1 = fs.readFileSync(file!, "utf8").trim().split("\n").length;
  // second player: fresh browser context, imports the file, continues, exports old+new
  const ctx2 = await browser.newContext({ acceptDownloads: true });
  const p2 = await ctx2.newPage();
  await p2.addInitScript(() => localStorage.setItem("geoseek_welcomed", "1"));
  await p2.goto("/");
  // resume by name from a fresh browser: lands in the first player's session, then switch back to a fresh one for the import test
  await p2.getByTestId("name-input").fill("e2e tester"); await p2.getByTestId("name-resume").click();
  await expect(p2.getByTestId("import-note")).toContainText("welcome back, E2E Tester");
  await expect(p2.getByTestId("mine")).toContainText("tries2solved0partly2");
  await p2.getByText("new session").click(); await expect(p2.getByTestId("mine")).toContainText("tries0solved0");
  await expect(p2.getByTestId("mine")).toContainText("tries0solved0");   // a different, empty session
  const triesBefore = (await (await p2.request.get(`${API}/api/stats`)).json()).pairs["hms_2018036596_2"].tries;
  await p2.getByTestId("import-file").setInputFiles(file!);
  await expect(p2.getByTestId("import-note")).toContainText("2 pairs played");
  await expect(p2.getByTestId("mine")).toContainText("tries2solved0partly2");
  const triesAfterImport = (await (await p2.request.get(`${API}/api/stats`)).json()).pairs["hms_2018036596_2"].tries;
  expect(triesAfterImport).toBe(triesBefore);                              // import never re-counts
  const sid2 = await p2.evaluate(() => localStorage.getItem("geoseek_session"));
  expect(sid2).not.toBe(sid);
  await p2.addInitScript((s) => localStorage.setItem("geoseek_session", s as string), sid2);
  await p2.goto("/#/play/discharge_cmems_21603100016_20191221");
  await p2.getByTestId("opt-river_discharge").check();
  await expect(p2.getByTestId("reveal")).toBeDisabled();                       // no confirming without a pin
  await p2.getByTestId("pin").click(); await p2.getByTestId("map").click({ position: { x: 530, y: 400 } });
  await p2.getByTestId("conf-7").click();
  await p2.getByTestId("reveal").click();
  await expect(p2.getByTestId("score")).toContainText("correct");
  await expect(p2.getByTestId("pair-stats")).toContainText("counts as a guess");
  await p2.getByRole("button", { name: "← list" }).click();
  await expect(p2.getByTestId("mine")).toContainText("tries3solved0partly2guessed1");
  const log2 = await (await p2.request.get(`${API}/api/session/${sid2}/export`)).text();
  expect(log2.trim().split("\n").length).toBeGreaterThan(lines1);           // old + new appended
  const l2 = log2.trim().split("\n");
  expect(JSON.parse(l2[0]).action).toBe("import");                                  // marker first: these lines are copies
  expect(l2[1]).toBe(fs.readFileSync(file!, "utf8").split("\n")[0]);               // then the old lines verbatim
  await ctx.close(); await ctx2.close();
});
