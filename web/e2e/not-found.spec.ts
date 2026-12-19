import { expect, test } from "@playwright/test";

test("an unknown address shows the store's own 404 page", async ({ page }) => {
  await page.goto("/no-such-page");
  await expect(
    page.getByRole("heading", { level: 1, name: "We can't find that page" }),
  ).toBeVisible();
  // The store header stays, so the visitor can carry on shopping.
  await expect(page.getByRole("link", { name: "Cart" })).toBeVisible();
  await page.getByRole("link", { name: "Back to the store" }).click();
  await expect(page).toHaveURL(/\/$/);
});
