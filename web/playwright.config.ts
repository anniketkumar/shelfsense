// Browser tests (Playwright) in e2e/. They run the built web app against a
// small fake API (e2e/fake-api.mjs), so no Python API, MySQL or Redis is needed.
// Run with `make web-e2e` (builds first) or `npm run e2e` after `npm run build`.
import { defineConfig, devices } from "@playwright/test";

const WEB_PORT = 3100;
const API_PORT = 8765;

export default defineConfig({
  testDir: "./e2e",
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://localhost:${WEB_PORT}`,
    trace: "off",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: "node e2e/fake-api.mjs",
      url: `http://localhost:${API_PORT}/health`,
      env: { FAKE_API_PORT: String(API_PORT) },
      reuseExistingServer: false,
    },
    {
      command: "node e2e/start-web.mjs",
      url: `http://localhost:${WEB_PORT}/api/health`,
      env: {
        PORT: String(WEB_PORT),
        HOSTNAME: "localhost",
        SHELFSENSE_API_URL: `http://localhost:${API_PORT}`,
        SHELFSENSE_ADMIN_PASSWORD: "e2e-admin-password",
        SHELFSENSE_MLFLOW_URL: "http://mlflow.test:5000/",
      },
      reuseExistingServer: false,
    },
  ],
});
