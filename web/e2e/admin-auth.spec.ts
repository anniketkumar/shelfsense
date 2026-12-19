import { expect, test } from "@playwright/test";

// The browser tests start the web app with SHELFSENSE_ADMIN_PASSWORD set to the
// value in playwright.config.ts.
const PASSWORD = "e2e-admin-password";

test("the admin console asks for the password first", async ({ page }) => {
  await page.goto("/admin/catalogue");
  await expect(page).toHaveURL(/\/admin\/login\?next=%2Fadmin%2Fcatalogue$/);
  await expect(
    page.getByRole("heading", { level: 1, name: "Admin console" }),
  ).toBeVisible();

  await page.getByLabel("Password").fill("wrong");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator("#admin-login-error")).toHaveText(
    "That password is not right. Please try again.",
  );
  await expect(page).toHaveURL(/\/admin\/login/);
});

test("logging in opens the console and logging out locks it again", async ({
  page,
}) => {
  await page.goto("/admin");
  await expect(page).toHaveURL(/\/admin\/login\?next=%2Fadmin$/);

  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/admin$/);
  await expect(
    page.getByRole("heading", { level: 1, name: "Overview" }),
  ).toBeVisible();

  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page).toHaveURL(/\/admin\/login$/);
  await page.goto("/admin");
  await expect(page).toHaveURL(/\/admin\/login\?next=%2Fadmin$/);
});
