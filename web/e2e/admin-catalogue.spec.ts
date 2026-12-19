import { expect, test, type Page } from "@playwright/test";

// The admin catalogue against the fake API (e2e/fake-api.mjs), which has 43
// made-up products and answers 503 for the search "down".
const PASSWORD = "e2e-admin-password";

async function logIn(page: Page, path: string) {
  await page.goto(path);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Catalogue" })).toBeVisible();
}

const rows = (page: Page) => page.locator("tbody tr");

test("the catalogue shows the first page of 10", async ({ page }) => {
  await logIn(page, "/admin/catalogue");
  await expect(page.locator("#catalogue-total")).toHaveText("43 products");
  await expect(rows(page)).toHaveCount(10);
  await expect(rows(page).first()).toContainText("Relaxed cotton tee 1");
  await expect(rows(page).first()).toContainText("0706016001");
  await expect(rows(page).first()).toContainText("12 Sep 2020");
  await expect(page.getByText("Showing 1–10 of 43")).toBeVisible();
  await expect(page.getByRole("link", { name: "Page 1" })).toHaveAttribute(
    "aria-current",
    "page",
  );
});

test("the page buttons load the next page from the API", async ({ page }) => {
  await logIn(page, "/admin/catalogue");
  await page.getByRole("link", { name: "Next page" }).click();
  await expect(page).toHaveURL(/\/admin\/catalogue\?page=2$/);
  await expect(page.getByText("Showing 11–20 of 43")).toBeVisible();
  await expect(rows(page).first()).toContainText("Linen-blend shirt 2");

  await page.getByRole("link", { name: "Page 5" }).click();
  await expect(page).toHaveURL(/page=5$/);
  await expect(rows(page)).toHaveCount(3);
  await expect(page.getByText("Showing 41–43 of 43")).toBeVisible();
});

test("search and category go into the URL and survive a reload", async ({
  page,
}) => {
  await logIn(page, "/admin/catalogue?page=3");
  await page.getByLabel("Category").selectOption("Shoes");
  await expect(page).toHaveURL(/\/admin\/catalogue\?category=Shoes$/);
  await expect(page.locator("#catalogue-total")).toHaveText(
    "6 matching products",
  );
  await expect(rows(page)).toHaveCount(6);

  await page.getByLabel("Category").selectOption("");
  await expect(page).toHaveURL(/\/admin\/catalogue$/);
  await expect(rows(page)).toHaveCount(10);
  await page.getByLabel("Search by product name").fill("knit");
  await page.getByLabel("Search by product name").press("Enter");
  await expect(page).toHaveURL(/\/admin\/catalogue\?q=knit$/);
  await expect(rows(page)).toHaveCount(6);
  await expect(rows(page).first()).toContainText("Ribbed knit cardigan");

  await page.reload();
  await expect(page.getByLabel("Search by product name")).toHaveValue("knit");
  await expect(rows(page)).toHaveCount(6);

  await page.goBack();
  await expect(page).toHaveURL(/\/admin\/catalogue$/);
  await expect(rows(page)).toHaveCount(10);
  await expect(page.getByLabel("Search by product name")).toHaveValue("");
});

test("a bookmarked address opens with its filters", async ({ page }) => {
  await logIn(page, "/admin/catalogue?q=dress&category=Garment+Full+body");
  await expect(page.getByLabel("Category")).toHaveValue("Garment Full body");
  await expect(page.getByLabel("Search by product name")).toHaveValue("dress");
  await expect(rows(page)).toHaveCount(6);
});

test("no matches and pages past the end say so", async ({ page }) => {
  await logIn(page, "/admin/catalogue?q=spaceship");
  await expect(
    page.getByText("No products match these filters."),
  ).toBeVisible();
  await expect(page.getByRole("navigation", { name: "Pages" })).toHaveCount(0);

  await page.goto("/admin/catalogue?page=99");
  await expect(page.getByText("There is no page 99.")).toBeVisible();
  await page.getByRole("link", { name: "back to page 1" }).click();
  await expect(rows(page)).toHaveCount(10);
});

test("an API error shows a message instead of the table", async ({ page }) => {
  await logIn(page, "/admin/catalogue?q=down");
  await expect(page.locator("#catalogue-unavailable")).toBeVisible();
  await expect(page.locator("table")).toHaveCount(0);
});

test("the catalogue needs the admin password", async ({ page }) => {
  await page.goto("/admin/catalogue?q=knit");
  await expect(page).toHaveURL(/\/admin\/login\?next=/);
});
