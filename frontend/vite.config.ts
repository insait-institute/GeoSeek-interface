import { defineConfig } from "vite";
import { execSync } from "node:child_process";

let version = "unknown";
try { version = execSync("git rev-parse --short HEAD", { stdio: ["ignore", "pipe", "ignore"] }).toString().trim(); } catch { /* not a git checkout */ }
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  define: { __APP_VERSION__: JSON.stringify(version) },   // logged with every episode, so a replay knows the UI it was played on
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": `http://127.0.0.1:${process.env.BACKEND_PORT ?? 8000}` } },
});
