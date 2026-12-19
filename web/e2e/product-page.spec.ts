import { expect, test } from "@playwright/test";

// Product ids come from e2e/fake-api.mjs: demo-0001-0 is the "Ribbed knit
// cardigan", demo-0002-5 has no similar items, demo-0002-4's similar items fail.

function similar(page: import("@playwright/test").Page) {
  return page.getByRole("region", { name: "Similar items" });
}

test("product page shows the product, a placeholder picture and similar items", async ({
  page,
}) => {
  await page.goto("/product/demo-0001-0");
  await expect(
    page.getByRole("heading", { level: 1, name: "Ribbed knit cardigan" }),
  ).toBeVisible();
  await expect(page.getByText("$34.99").first()).toBeVisible();
  // The fake product has no image_url, so the drawn placeholder shows.
  await expect(page.getByTestId("product-image").first()).toBeVisible();
  await expect(page.getByRole("button", { name: "Add to cart" })).toBeVisible();
  await expect(similar(page).getByRole("link")).not.toHaveCount(0);
  await expect(similar(page)).not.toContainText("Ribbed knit cardigan");
});

test("a similar item opens its own product page", async ({ page }) => {
  await page.goto("/product/demo-0001-0");
  const first = similar(page).getByRole("link").first();
  const name = await first.locator("p").first().innerText();
  await first.click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(name);
});

test("the back link returns to the page the visitor came from", async ({
  page,
}) => {
  await page.goto("/");
  await page
    .getByRole("region", { name: "Trending" })
    .getByRole("link")
    .first()
    .click();
  await expect(page).toHaveURL(/\/product\//);
  await page.getByRole("link", { name: "Back" }).click();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByRole("region", { name: "Trending" })).toBeVisible();
});

test("the back link opens the home page when the visitor came from elsewhere", async ({
  page,
}) => {
  await page.goto("/product/demo-0001-0");
  await page.getByRole("link", { name: "Back" }).click();
  await expect(page).toHaveURL(/\/$/);
});

test("an unknown product shows the 404 page", async ({ page }) => {
  await page.goto("/product/no-such-product");
  await expect(
    page.getByRole("heading", { name: "We can't find that product" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Back to the store" }).click();
  await expect(page).toHaveURL(/\/$/);
});

test("a new product says it has no similar items yet", async ({ page }) => {
  await page.goto("/product/demo-0002-5");
  await expect(similar(page)).toContainText("No similar items yet");
});

test("the product still shows when similar items fail", async ({ page }) => {
  await page.goto("/product/demo-0002-4");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(similar(page)).toContainText("can't be loaded right now");
});
