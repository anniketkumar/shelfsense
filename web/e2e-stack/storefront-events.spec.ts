import { writeFileSync } from "node:fs";

import { expect, test } from "@playwright/test";

// Set by tests/serving/test_storefront_events_e2e.py.
const CUSTOMER_ID = process.env.STACK_CUSTOMER_ID ?? "";
const RESULT_FILE = process.env.STACK_RESULT_FILE ?? "";

test("a shopper clicks a recommended item and adds it to the cart", async ({
  page,
  context,
  baseURL,
}) => {
  expect(CUSTOMER_ID, "STACK_CUSTOMER_ID is not set").not.toBe("");
  await context.addCookies([
    { name: "shelfsense_customer", value: CUSTOMER_ID, url: baseURL! },
  ]);

  // Every event our server passed on to the API (answered 202).
  const sent: string[] = [];
  page.on("response", (response) => {
    if (response.url().endsWith("/api/events") && response.status() === 202) {
      const body = response.request().postDataJSON() as {
        events: { type: string }[];
      };
      sent.push(...body.events.map((e) => e.type));
    }
  });

  await page.goto("/");
  const first = page
    .getByRole("region", { name: "Recommended for you" })
    .getByRole("link")
    .first();
  const productId = (await first.getAttribute("href"))!.split("/").pop()!;
  await first.click();
  await expect(page).toHaveURL(new RegExp(`/product/${productId}$`));

  await page.getByRole("button", { name: "Add to cart" }).click();
  // The batch goes out about a second later.
  await expect.poll(() => sent).toEqual(["click", "add_to_cart"]);

  // The Python side checks MySQL and the bandit for this product.
  if (RESULT_FILE) writeFileSync(RESULT_FILE, JSON.stringify({ productId }));
});
