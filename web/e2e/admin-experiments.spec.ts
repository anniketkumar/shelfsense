import { expect, test, type Page } from "@playwright/test";

// The admin experiments page against the fake API (e2e/fake-api.mjs), which
// answers six rows of three made-up experiments.
const PASSWORD = "e2e-admin-password";

async function logIn(page: Page) {
  await page.goto("/admin/experiments");
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("heading", { name: "Experiments", level: 1 }),
  ).toBeVisible();
}

const card = (page: Page, name: string) =>
  page.locator(`section[data-experiment="${name}"]`);

test("every row of the experiments table is shown", async ({ page }) => {
  await logIn(page);
  await expect(page.locator("#experiments-total")).toHaveText("3 experiments");
  await expect(page.locator("section[data-experiment] tbody tr")).toHaveCount(
    6,
  );
  await expect(page.getByRole("link", { name: "Experiments" })).toHaveAttribute(
    "aria-current",
    "page",
  );
});

test("the simulated A/B test is inconclusive", async ({ page }) => {
  await logIn(page);
  const sim = card(page, "sim-ab-ranker-vs-bandit");
  await expect(sim.getByText("Inconclusive")).toHaveCount(2);
  await expect(sim).toContainText(
    "No clear difference. linucb:v2 was 0.66% lower, but the interval includes zero",
  );
  await expect(sim.locator("li[aria-label]")).toHaveCount(5);
  await expect(sim.locator("tbody tr").first()).toContainText("ranker:v2");
});

test("a clear win and a running experiment", async ({ page }) => {
  await logIn(page);
  const win = card(page, "linucb-vs-popular");
  await expect(win.locator('[data-result="A/B test"]')).toContainText("Better");
  await expect(win).toContainText("The estimators disagree");
  const live = card(page, "eps-greedy-live");
  await expect(live.getByText("Running", { exact: true })).toBeVisible();
  await expect(live).toContainText("have not been saved yet");
});
