import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { AdminShell, isActive } from "./admin-shell";

const nav = vi.hoisted(() => ({ pathname: "/admin" }));
vi.mock("next/navigation", () => ({ usePathname: () => nav.pathname }));
vi.mock("@/app/admin/actions", () => ({ logOut: vi.fn() }));

describe("AdminShell", () => {
  beforeEach(() => {
    nav.pathname = "/admin";
  });

  it("shows every admin link and the page content", () => {
    render(<AdminShell>overview body</AdminShell>);
    for (const name of [
      "Overview",
      "Catalogue",
      "Experiments",
      "Models",
      "Store",
    ]) {
      expect(screen.getByRole("link", { name })).toBeInTheDocument();
    }
    // A form button, so link prefetching can't log the admin out.
    expect(screen.getByRole("button", { name: "Log out" })).toBeInTheDocument();
    expect(screen.getByRole("main")).toHaveTextContent("overview body");
  });

  it("marks only the current page's link", () => {
    nav.pathname = "/admin/catalogue";
    render(<AdminShell>x</AdminShell>);
    expect(screen.getByRole("link", { name: "Catalogue" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("link", { name: "Overview" })).not.toHaveAttribute(
      "aria-current",
    );
  });
});

describe("isActive", () => {
  it("keeps Overview to /admin itself and others active on sub-pages", () => {
    expect(isActive("/admin/models", "/admin")).toBe(false);
    expect(isActive("/admin/models/3", "/admin/models")).toBe(true);
    expect(isActive("/admin/modelsx", "/admin/models")).toBe(false);
  });
});
