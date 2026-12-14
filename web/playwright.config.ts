import { defineConfig, devices } from "@playwright/test";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));

// End-to-end tests drive the built UI served by the real Python API and isolated worker,
// using the deterministic fixture model (no downloads). Each run gets a fresh data directory.
const PORT = Number(process.env.E2E_PORT ?? 8766);
const HOME = process.env.E2E_HOME ?? path.join(os.tmpdir(), `anatomica-e2e-${Date.now()}`);
const BIN =
  process.env.ANATOMICA_BIN ??
  (process.platform === "win32"
    ? path.resolve(HERE, "..", ".venv", "Scripts", "anatomica.exe")
    : "anatomica");

export default defineConfig({
  testDir: "./e2e",
  timeout: 90_000,
  expect: { timeout: 30_000 },
  fullyParallel: false, // one inference worker: keep tests serial and deterministic
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1400, height: 900 } } }],
  webServer: {
    command: `"${BIN}" --home "${HOME}" serve --port ${PORT}`,
    url: `http://127.0.0.1:${PORT}/health`,
    timeout: 120_000,
    reuseExistingServer: false,
    stdout: "pipe",
    stderr: "pipe",
  },
});
