import { expect, test, type BrowserContext, type Page } from "@playwright/test";

const BUDGET_MS = 1500; // issue #53: the recommendation row renders in < 1.5 s

function recommendations(page: Page) {
  return page.getByRole("region", { name: "Recommended for you" });
}

function trending(page: Page) {
  return page.getByRole("region", { name: "Trending" });
}

// The fake API misbehaves for these made-up customers (see e2e/fake-api.mjs).
async function shopAs(context: BrowserContext, customerId: string) {
  await context.addCookies([
    {
      name: "shelfsense_customer",
      value: customerId,
      url: "http://localhost:3100",
    },
  ]);
}

test("home page shows recommendations and trending", async ({ page }) => {
  await page.goto("/");
  await expect(recommendations(page)).toContainText("Relaxed cotton tee");
  await expect(trending(page)).toContainText("Oversized hoodie");
  await expect(
    page.getByRole("heading", { level: 1, name: /Pick a demo customer/ }),
  ).toBeVisible();
});

test("the recommendation row renders within 1.5 s", async ({
  page,
  context,
}) => {
  await shopAs(context, "demo-0001");
  await page.goto("/"); // first visit warms up the server
  await page.reload({ waitUntil: "commit" });
  const started = Date.now();
  await expect(recommendations(page)).toContainText("Ribbed knit cardigan");
  expect(Date.now() - started).toBeLessThan(BUDGET_MS);
});

test("placeholder cards show while recommendations load", async ({
  page,
  context,
}) => {
  await shopAs(context, "test-slow");
  await page.goto("/", { waitUntil: "commit" });
  await expect(recommendations(page)).toHaveAttribute("aria-busy", "true");
  await expect(recommendations(page)).toContainText("Relaxed cotton tee");
  await expect(recommendations(page)).not.toHaveAttribute("aria-busy");
});

test("best sellers are shown if the API fails", async ({ page, context }) => {
  await shopAs(context, "test-down");
  await page.goto("/");
  await expect(recommendations(page)).toContainText(
    "Personal picks can't be loaded right now",
  );
  await expect(recommendations(page)).toContainText("Oversized hoodie");
});

test("a stuck API falls back within 1.5 s", async ({ page, context }) => {
  await shopAs(context, "test-hang");
  await page.goto("/");
  await page.reload({ waitUntil: "commit" });
  const started = Date.now();
  await expect(recommendations(page)).toContainText(
    "Personal picks can't be loaded right now",
  );
  expect(Date.now() - started).toBeLessThan(BUDGET_MS);
});

test("the switch hides and shows the Exploring tag", async ({
  page,
  context,
}) => {
  await shopAs(context, "demo-0001");
  await page.goto("/");
  const tag = recommendations(page).getByText("Exploring", { exact: true });
  const toggle = page.getByRole("switch", { name: "Show exploration picks" });
  await expect(tag).toBeVisible();
  await expect(toggle).toHaveAttribute("aria-checked", "true");

  await toggle.click();
  await expect(tag).toBeHidden();
  await expect(toggle).toHaveAttribute("aria-checked", "false");

  await toggle.click();
  await expect(tag).toBeVisible();
});
