import { expect, test } from "@playwright/test";

// demo-0001-0 is the "Ribbed knit cardigan" ($34.99) in e2e/fake-api.mjs.

test("Add to cart fills the cart page and the header badge", async ({
  page,
}) => {
  await page.goto("/product/demo-0001-0");
  await page.getByRole("button", { name: "Add to cart" }).click();
  await expect(page.getByRole("link", { name: "Cart, 1 item" })).toBeVisible();

  await page.getByRole("link", { name: "Cart, 1 item" }).click();
  await expect(page).toHaveURL(/\/cart$/);
  await expect(
    page.getByRole("heading", { level: 1, name: "Your cart" }),
  ).toBeVisible();
  const items = page.getByRole("list", { name: "Items in your cart" });
  await expect(items).toContainText("Ribbed knit cardigan");

  await page
    .getByRole("button", { name: "One more Ribbed knit cardigan" })
    .click();
  const summary = page.getByRole("complementary", { name: "Summary" });
  await expect(summary).toContainText("$69.98");
  await expect(page.getByRole("link", { name: "Cart, 2 items" })).toBeVisible();
  await expect(
    summary.getByRole("button", { name: "Checkout" }),
  ).toBeDisabled();
  await expect(
    page.getByRole("region", { name: "You might also like" }),
  ).toBeVisible();

  // The cart is kept in the browser, so it survives a reload.
  await page.reload();
  await expect(items).toContainText("Ribbed knit cardigan");

  await page
    .getByRole("button", { name: "Remove Ribbed knit cardigan" })
    .click();
  await expect(page.getByText("Your cart is empty")).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Cart", exact: true }),
  ).toBeVisible();
});
