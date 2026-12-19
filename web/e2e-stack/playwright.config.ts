// The browser half of the full-stack test of event tracking (issue #55).
// It is not run on its own: tests/serving/test_storefront_events_e2e.py starts
// the real API (on real MySQL + Redis) and the built web app, runs this, then
// checks MySQL and the bandit. STACK_WEB_URL says where the web app is.
import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: ".",
  forbidOnly: !!process.env.CI,
  reporter: "list",
  use: { baseURL: process.env.STACK_WEB_URL, trace: "off" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
