import { expect, test, type APIRequestContext } from "@playwright/test";

// The fake API (e2e/fake-api.mjs) keeps the events it gets; read them back.
const FAKE_API = "http://localhost:8765";
const LIST_ID = "00000000-0000-4000-8000-000000000000"; // the fake's request_id

type SentEvent = { request_id: string; product_id: string; type: string };

async function eventsFor(request: APIRequestContext, productId: string) {
  const response = await request.get(`${FAKE_API}/test/events`);
  const { events } = (await response.json()) as { events: SentEvent[] };
  return events
    .filter((e) => e.product_id === productId)
    .map((e) => [e.type, e.request_id]);
}

test("a click and an add-to-cart on a recommended item reach the API", async ({
  page,
  context,
  request,
}) => {
  await context.addCookies([
    {
      name: "shelfsense_customer",
      value: "demo-0002",
      url: "http://localhost:3100",
    },
  ]);
  await page.goto("/");
  // James Okafor's second pick is demo-0002-1 in the fake API.
  await page
    .getByRole("region", { name: "Recommended for you" })
    .getByRole("link")
    .nth(1)
    .click();
  await expect(page).toHaveURL(/\/product\/demo-0002-1$/);
  await page.getByRole("button", { name: "Add to cart" }).click();

  await expect
    .poll(() => eventsFor(request, "demo-0002-1"))
    .toEqual([
      ["click", LIST_ID],
      ["add_to_cart", LIST_ID],
    ]);
});

test("events still waiting are sent when the shopper leaves the page", async ({
  page,
  context,
  request,
}) => {
  await context.addCookies([
    {
      name: "shelfsense_customer",
      value: "demo-0002",
      url: "http://localhost:3100",
    },
  ]);
  await page.goto("/");
  await page
    .getByRole("region", { name: "Recommended for you" })
    .getByRole("link")
    .nth(2)
    .click();
  await page.getByRole("button", { name: "Add to cart" }).click();
  // Leave at once, before the 1 s batch timer: the page-leave beacon sends them.
  await page.goto("about:blank");

  await expect
    .poll(() => eventsFor(request, "demo-0002-2"))
    .toEqual([
      ["click", LIST_ID],
      ["add_to_cart", LIST_ID],
    ]);
});

test("a product opened from Trending sends no events", async ({
  page,
  request,
}) => {
  await page.goto("/");
  const card = page
    .getByRole("region", { name: "Trending" })
    .getByRole("link")
    .first();
  const href = await card.getAttribute("href");
  const productId = href!.split("/").pop()!;
  await card.click();
  await page.getByRole("button", { name: "Add to cart" }).click();
  await page.goto("about:blank");
  // Give a wrongly sent event time to arrive before checking there is none.
  await page.waitForTimeout(1500);
  expect(await eventsFor(request, productId)).toEqual([]);
});
