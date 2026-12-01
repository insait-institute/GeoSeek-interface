import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 180_000,
  expect: { timeout: 45_000 },   // live fetches through eodata_fetchers take 3-15 s each
  use: { baseURL: process.env.BASE_URL ?? "http://127.0.0.1:5173", viewport: { width: 1440, height: 900 } },
  workers: 1,   // the specs share one backend and its benchmark; run them one after another
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
});
