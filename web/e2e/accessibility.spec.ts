import AxeBuilder from "@axe-core/playwright";
import { expect, test, type BrowserContext, type Page } from "@playwright/test";

// Automatic accessibility check (axe-core) on every page, on a desktop and a
// phone screen. axe finds problems a program can see: missing labels and alt
// text, low colour contrast, wrong heading/landmark structure, bad ARIA.
// It cannot judge everything (for example whether alt text makes sense), so
// docs/web_quality_report.md also lists the checks done by hand.

const PASSWORD = "e2e-admin-password";
const WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

async function shopAs(context: BrowserContext, customerId: string) {
  await context.addCookies([
    {
      name: "shelfsense_customer",
      value: customerId,
      domain: "localhost",
      path: "/",
    },
  ]);
}

async function logIn(page: Page) {
  await page.goto("/admin/login");
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/admin$/);
}

async function expectNoViolations(page: Page) {
  // Wait until streamed sections (Suspense boxes) have finished loading.
  await page.waitForLoadState("networkidle");
  const results = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze();
  const summary = results.violations.map((v) => ({
    rule: v.id,
    impact: v.impact,
    where: v.nodes.map((n) => n.target.join(" ")),
  }));
  expect(summary).toEqual([]);
}

const STORE_PAGES: { name: string; path: string; customer?: string }[] = [
  { name: "home, new visitor", path: "/" },
  { name: "home, demo customer", path: "/", customer: "demo-0001" },
  { name: "home, API down", path: "/", customer: "test-down" },
  { name: "product page", path: "/product/demo-0001-0" },
  { name: "product not found", path: "/product/no-such-product" },
  { name: "unknown page", path: "/no-such-page" },
  { name: "empty cart", path: "/cart" },
];

const ADMIN_PAGES = [
  "/admin",
  "/admin/catalogue",
  "/admin/experiments",
  "/admin/models",
];

for (const screen of [
  { label: "desktop", viewport: { width: 1280, height: 900 } },
  { label: "phone", viewport: { width: 390, height: 844 } },
]) {
  test.describe(`accessibility on ${screen.label}`, () => {
    test.use({ viewport: screen.viewport });

    for (const p of STORE_PAGES) {
      test(`${p.name} has no axe violations`, async ({ page, context }) => {
        if (p.customer) await shopAs(context, p.customer);
        await page.goto(p.path);
        await expectNoViolations(page);
      });
    }

    test("cart with an item has no axe violations", async ({ page }) => {
      await page.goto("/product/demo-0001-0");
      await page.getByRole("button", { name: /add to cart/i }).click();
      await page.goto("/cart");
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await expectNoViolations(page);
    });

    test("admin login has no axe violations", async ({ page }) => {
      await page.goto("/admin/login");
      await expectNoViolations(page);
    });

    for (const path of ADMIN_PAGES) {
      test(`${path} has no axe violations`, async ({ page }) => {
        await logIn(page);
        await page.goto(path);
        await expectNoViolations(page);
      });
    }
  });
}
