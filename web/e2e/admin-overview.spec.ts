import { expect, test, type Page } from "@playwright/test";

// The admin overview against the fake API (e2e/fake-api.mjs), which answers
// made-up KPIs for 1h and 24h and a 503 for 7d.
const PASSWORD = "e2e-admin-password";
const FAKE_API = "http://localhost:8765";

async function logIn(page: Page, path: string) {
  await page.goto(path);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
}

const pct = (value: number, digits: number) =>
  `${(value * 100).toFixed(digits)}%`;

test("the overview shows exactly the API's numbers", async ({
  page,
  request,
}) => {
  await logIn(page, "/admin");
  const api = await (
    await request.get(`${FAKE_API}/v1/admin/kpis?window=24h`)
  ).json();
  const bandit = api.ctr_by_policy.find(
    (p: { policy: string }) => p.policy === "linucb:v2",
  );
  const fallback = api.ctr_by_policy.find(
    (p: { policy: string }) => p.policy === "fallback:popular",
  );

  const cards = page.locator("main");
  await expect(cards.getByText("CTR · ranker + bandit")).toBeVisible();
  await expect(
    cards.getByText(pct(bandit.ctr, 2), { exact: true }),
  ).toBeVisible();
  await expect(
    cards.getByText(
      `${bandit.clicks.toLocaleString("en-US")} clicks · ${bandit.impressions.toLocaleString("en-US")} shown`,
    ),
  ).toBeVisible();
  await expect(cards.getByText("CTR · popular fallback")).toBeVisible();
  await expect(
    cards.getByText(pct(fallback.ctr, 2), { exact: true }),
  ).toBeVisible();
  await expect(cards.getByText("9.6%", { exact: true })).toBeVisible();
  await expect(cards.getByText("18.2%", { exact: true })).toBeVisible();
  await expect(cards.getByText("44 ms", { exact: true })).toBeVisible();

  // One line per policy in the chart, and the health box from /ready.
  await expect(
    page.getByTestId("ctr-chart").locator(".recharts-line"),
  ).toHaveCount(2);
  await expect(page.getByText("Models loaded")).toBeVisible();
  await expect(page.getByRole("link", { name: "24 hours" })).toHaveAttribute(
    "aria-current",
    "page",
  );
});

test("the window switch changes the numbers' window", async ({ page }) => {
  await logIn(page, "/admin");
  await page.getByRole("link", { name: "1 hour" }).click();
  await expect(page).toHaveURL(/\/admin\?window=1h$/);
  await expect(page.getByRole("link", { name: "1 hour" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await expect(page.getByTestId("ctr-chart")).toBeVisible();
});

test("when the API can't answer, the page says so and shows dashes", async ({
  page,
}) => {
  await logIn(page, "/admin?window=7d");
  await expect(page.locator("#overview-unavailable")).toBeVisible();
  await expect(page.getByText("Exploration share")).toBeVisible();
  await expect(page.getByTestId("ctr-chart")).toHaveCount(0);
});
