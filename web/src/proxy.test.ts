// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ADMIN_COOKIE, createSessionToken } from "@/lib/admin-session";

import { config, proxy } from "./proxy";

const BASE = "http://localhost:3000";

function request(path: string, cookie?: string): NextRequest {
  const headers = cookie ? { cookie: `${ADMIN_COOKIE}=${cookie}` } : undefined;
  return new NextRequest(`${BASE}${path}`, { headers });
}

describe("admin proxy", () => {
  beforeEach(() => {
    vi.stubEnv("SHELFSENSE_ADMIN_PASSWORD", "s3cret");
  });
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("runs only on /admin pages", () => {
    expect(config.matcher).toEqual(["/admin", "/admin/:path*"]);
  });

  it("redirects a visitor without a login to the login page", async () => {
    const response = await proxy(request("/admin/catalogue?page=2"));
    expect(response.status).toBe(307);
    const location = new URL(response.headers.get("location")!);
    expect(location.pathname).toBe("/admin/login");
    expect(location.searchParams.get("next")).toBe("/admin/catalogue?page=2");
  });

  it("redirects a forged or old-password cookie", async () => {
    expect((await proxy(request("/admin", "123.abc"))).status).toBe(307);
    const old = await createSessionToken("old-password");
    expect((await proxy(request("/admin", old))).status).toBe(307);
  });

  it("lets a logged-in admin through", async () => {
    const token = await createSessionToken("s3cret");
    const response = await proxy(request("/admin", token));
    expect(response.headers.get("location")).toBeNull();
    expect(response.headers.get("x-middleware-next")).toBe("1");
  });

  it("always shows the login page itself", async () => {
    const response = await proxy(request("/admin/login?next=/admin"));
    expect(response.headers.get("x-middleware-next")).toBe("1");
  });

  it("keeps everyone out when no password is set", async () => {
    const token = await createSessionToken("s3cret");
    vi.stubEnv("SHELFSENSE_ADMIN_PASSWORD", "");
    expect((await proxy(request("/admin", token))).status).toBe(307);
  });
});
