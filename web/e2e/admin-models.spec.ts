import { expect, test, type Page } from "@playwright/test";

// The admin models page against the fake API (e2e/fake-api.mjs), which serves
// three models; POST /test/promote stands in for `make promote` + an API restart.
const PASSWORD = "e2e-admin-password";
const FAKE_API = "http://localhost:8765";

async function logIn(page: Page) {
  await page.goto("/admin/models");
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("heading", { name: "Models", level: 1 }),
  ).toBeVisible();
}

const row = (page: Page, component: string) =>
  page.locator("tbody tr", { hasText: component });

test("every model the API serves is listed with a link to MLflow", async ({
  page,
}) => {
  await logIn(page);
  await expect(page.locator("tbody tr")).toHaveCount(3);
  await expect(page.locator("#serving-mode")).toHaveText(
    "● Serving mode: full",
  );
  const ranker = row(page, "Ranker");
  await expect(ranker).toContainText("v2");
  await expect(ranker).toContainText("@staging");
  await expect(ranker).toContainText("13 Dec 2026, 10:40 UTC");
  await expect(ranker.getByRole("link")).toHaveAttribute(
    "href",
    "http://mlflow.test:5000/#/models/ranker/versions/2",
  );
  await expect(page.getByRole("link", { name: "Models" })).toHaveAttribute(
    "aria-current",
    "page",
  );
});

test("a promotion shows up", async ({ page, request }) => {
  await logIn(page);
  // The fake starts with bandit-policy v2.
  const promoted = await request.post(`${FAKE_API}/test/promote`, {
    data: {
      name: "bandit-policy",
      version: "3",
      promoted_at: "2026-12-19T10:30:00Z",
    },
  });
  expect(promoted.ok()).toBe(true);
  await page.reload();
  const bandit = row(page, "Bandit policy");
  await expect(bandit).toContainText("v3");
  await expect(bandit).toContainText("19 Dec 2026, 10:30 UTC");
  await expect(bandit.getByRole("link")).toHaveAttribute(
    "href",
    "http://mlflow.test:5000/#/models/bandit-policy/versions/3",
  );
});
