import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { CART_STORAGE_KEY, resetCartStoreForTests } from "@/lib/cart-store";

import { CartView } from "./cart-view";

function saveCart(lines: object[]) {
  window.localStorage.setItem(CART_STORAGE_KEY, JSON.stringify({ lines }));
}

const cardigan = {
  productId: "0706016001",
  name: "Ribbed knit cardigan",
  category: "Garment Upper body",
  colour: "Black",
  price: 34.99,
  quantity: 1,
};
const trousers = {
  productId: "0599580017",
  name: "Wide-leg trousers",
  category: "Garment Lower body",
  colour: "Beige",
  price: 29.99,
  quantity: 1,
};

afterEach(() => {
  window.localStorage.clear();
  resetCartStoreForTests();
});

describe("CartView", () => {
  it("shows the rows, the total and a turned-off checkout", () => {
    saveCart([cardigan, trousers]);
    render(<CartView />);
    expect(screen.getByText("2 items")).toBeInTheDocument();
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    const summary = screen.getByRole("complementary", { name: "Summary" });
    expect(within(summary).getAllByText("$64.98")).toHaveLength(2);
    expect(
      within(summary).getByRole("button", { name: "Checkout" }),
    ).toBeDisabled();
  });

  it("the stepper changes the quantity and the totals", () => {
    saveCart([cardigan]);
    render(<CartView />);
    fireEvent.click(
      screen.getByRole("button", { name: "One more Ribbed knit cardigan" }),
    );
    expect(screen.getByText("2 items")).toBeInTheDocument();
    expect(screen.getAllByText("$69.98").length).toBeGreaterThan(0);
  });

  it("Remove takes the row out; the last one leaves the empty cart", () => {
    saveCart([cardigan, trousers]);
    render(<CartView />);
    fireEvent.click(
      screen.getByRole("button", { name: "Remove Wide-leg trousers" }),
    );
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    // "-" on a single item removes it too.
    const stepper = screen.getByRole("group", {
      name: "Quantity of Ribbed knit cardigan",
    });
    fireEvent.click(
      within(stepper).getByRole("button", {
        name: "One fewer Ribbed knit cardigan",
      }),
    );
    expect(screen.getByText("Your cart is empty")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Keep shopping" })).toHaveAttribute(
      "href",
      "/",
    );
  });
});
