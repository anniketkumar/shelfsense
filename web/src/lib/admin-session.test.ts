// @vitest-environment node
import { describe, expect, it } from "vitest";

import {
  ADMIN_SESSION_SECONDS,
  createSessionToken,
  isAdminPassword,
  isValidSessionToken,
  safeNextPath,
} from "./admin-session";

const NOW = 1_800_000_000;

describe("isAdminPassword", () => {
  it("accepts only the exact password", async () => {
    expect(await isAdminPassword("s3cret", "s3cret")).toBe(true);
    expect(await isAdminPassword("s3cret ", "s3cret")).toBe(false);
    expect(await isAdminPassword("", "s3cret")).toBe(false);
  });

  it("lets nobody in when no password is set", async () => {
    expect(await isAdminPassword("", null)).toBe(false);
    expect(await isAdminPassword("anything", null)).toBe(false);
  });
});

describe("session token", () => {
  it("is valid for the same password until it expires", async () => {
    const token = await createSessionToken("s3cret", NOW);
    expect(token).not.toContain("s3cret");
    expect(await isValidSessionToken(token, "s3cret", NOW + 60)).toBe(true);
    expect(
      await isValidSessionToken(token, "s3cret", NOW + ADMIN_SESSION_SECONDS),
    ).toBe(false);
  });

  it("stops working when the password changes", async () => {
    const token = await createSessionToken("old", NOW);
    expect(await isValidSessionToken(token, "new", NOW)).toBe(false);
    expect(await isValidSessionToken(token, null, NOW)).toBe(false);
  });

  it("rejects a token with a changed expiry or junk", async () => {
    const token = await createSessionToken("s3cret", NOW);
    const [, signature] = token.split(".");
    const later = `${NOW + 10 * ADMIN_SESSION_SECONDS}.${signature}`;
    expect(await isValidSessionToken(later, "s3cret", NOW)).toBe(false);
    for (const junk of [
      undefined,
      "",
      "abc",
      "1.2",
      `${NOW}.${"A".repeat(43)}`,
    ]) {
      expect(await isValidSessionToken(junk, "s3cret", NOW)).toBe(false);
    }
  });
});

describe("safeNextPath", () => {
  it("keeps admin pages", () => {
    expect(safeNextPath("/admin")).toBe("/admin");
    expect(safeNextPath("/admin/catalogue?page=2")).toBe(
      "/admin/catalogue?page=2",
    );
  });

  it("sends anything else to /admin", () => {
    for (const bad of [
      null,
      "",
      "/",
      "https://evil.example/admin",
      "//evil.example",
      "/administrator",
      "/admin/login",
      "/admin/\\evil",
    ]) {
      expect(safeNextPath(bad)).toBe("/admin");
    }
  });
});
