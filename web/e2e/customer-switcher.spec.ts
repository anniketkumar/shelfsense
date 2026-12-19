import { expect, test, type Page } from "@playwright/test";

function recommendations(page: Page) {
  return page.getByRole("region", { name: "Recommended for you" });
}

async function switchTo(page: Page, name: string) {
  await page.getByRole("button", { name: /Change demo customer/ }).click();
  await page.getByRole("button", { name: new RegExp(`^${name}`) }).click();
}

test("switching the demo customer changes the recommendations", async ({
  page,
  context,
}) => {
  await page.goto("/");

  // No cookie yet: a new visitor gets the cold-start list.
  await expect(
    page.getByRole("button", {
      name: "Shopping as New visitor. Change demo customer",
    }),
  ).toBeVisible();
  await expect(recommendations(page)).toContainText("Relaxed cotton tee");

  // Shop as Mei Lin: her knitwear picks replace the cold-start list.
  await switchTo(page, "Mei Lin");
  await expect(recommendations(page)).toContainText("Ribbed knit cardigan");
  await expect(recommendations(page)).not.toContainText("Relaxed cotton tee");
  await expect(
    page.getByRole("button", {
      name: "Shopping as Mei Lin. Change demo customer",
    }),
  ).toBeVisible();

  // The choice is kept in a cookie, so it survives a reload.
  const cookies = await context.cookies();
  expect(cookies.find((c) => c.name === "shelfsense_customer")?.value).toBe(
    "demo-0001",
  );
  await page.reload();
  await expect(recommendations(page)).toContainText("Ribbed knit cardigan");

  // A different customer gets a different list.
  await switchTo(page, "James Okafor");
  await expect(recommendations(page)).toContainText("Wide-leg trousers");
  await expect(recommendations(page)).not.toContainText("Ribbed knit cardigan");

  // Back to "New visitor": the cold-start list again.
  await switchTo(page, "New visitor");
  await expect(recommendations(page)).toContainText("Relaxed cotton tee");
});

test("Escape closes the customer list", async ({ page }) => {
  await page.goto("/");
  const pill = page.getByRole("button", { name: /Change demo customer/ });
  await pill.click();
  await expect(page.getByText("Shop as a demo customer")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByText("Shop as a demo customer")).toBeHidden();
  await expect(pill).toBeFocused();
});
