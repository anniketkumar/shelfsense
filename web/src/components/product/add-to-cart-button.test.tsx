import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const trackAddToCart = vi.fn<(productId: string) => boolean>();
vi.mock("@/lib/track", () => ({ trackAddToCart }));

const { AddToCartButton } = await import("./add-to-cart-button");
const { resetCartStoreForTests, CART_STORAGE_KEY } =
  await import("@/lib/cart-store");

const cardigan = {
  productId: "0706016001",
  name: "Ribbed knit cardigan",
  category: "Garment Upper body",
  colour: "Black",
  price: 34.99,
};

afterEach(() => {
  vi.useRealTimers();
  trackAddToCart.mockReset();
  window.localStorage.clear();
  resetCartStoreForTests();
});

describe("AddToCartButton", () => {
  it("confirms the press for 2 s, then resets", () => {
    vi.useFakeTimers();
    render(<AddToCartButton product={cardigan} />);

    fireEvent.click(screen.getByRole("button", { name: "Add to cart" }));
    expect(screen.getByRole("button")).toHaveTextContent("Added to cart");
    expect(screen.getByRole("status")).toHaveTextContent(
      "Ribbed knit cardigan added to cart",
    );

    act(() => vi.advanceTimersByTime(2000));
    expect(screen.getByRole("button")).toHaveTextContent(/^Add to cart$/);
  });

  it("sends an add_to_cart event for the product", () => {
    render(<AddToCartButton product={cardigan} />);
    fireEvent.click(screen.getByRole("button", { name: "Add to cart" }));
    expect(trackAddToCart).toHaveBeenCalledExactlyOnceWith("0706016001");
  });

  it("puts the product in the cart, one more on each press", () => {
    render(<AddToCartButton product={cardigan} />);
    const button = screen.getByRole("button");
    fireEvent.click(button);
    fireEvent.click(button);
    const saved = JSON.parse(window.localStorage.getItem(CART_STORAGE_KEY)!);
    expect(saved.lines).toEqual([{ ...cardigan, quantity: 2 }]);
  });
});
