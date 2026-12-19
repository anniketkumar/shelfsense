import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { StoreShell } from "./store-shell";

describe("StoreShell", () => {
  it("wraps the page in header, main and footer", () => {
    render(<StoreShell>page body</StoreShell>);
    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(screen.getByRole("main")).toHaveTextContent("page body");
    expect(screen.getByRole("contentinfo")).toHaveTextContent(
      "No real orders.",
    );
  });

  it("has the store sections, search and the cart", () => {
    render(<StoreShell>x</StoreShell>);
    const nav = screen.getByRole("navigation", { name: "Store sections" });
    expect(nav).toHaveTextContent("WomenMenKidsSport");
    expect(screen.getAllByRole("search").length).toBeGreaterThan(0);
    expect(screen.getByRole("link", { name: "Cart" })).toHaveAttribute(
      "href",
      "/cart",
    );
  });

  it("shows the cart count and the extra header actions", () => {
    render(
      <StoreShell
        cartCount={2}
        actions={<button type="button">Mei Lin</button>}
      >
        x
      </StoreShell>,
    );
    expect(
      screen.getByRole("link", { name: "Cart, 2 items" }),
    ).toHaveTextContent("2");
    expect(screen.getByRole("button", { name: "Mei Lin" })).toBeInTheDocument();
  });
});
