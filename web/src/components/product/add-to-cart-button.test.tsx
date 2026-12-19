import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const trackAddToCart = vi.fn<(productId: string) => boolean>();
vi.mock("@/lib/track", () => ({ trackAddToCart }));

const { AddToCartButton } = await import("./add-to-cart-button");

afterEach(() => {
  vi.useRealTimers();
  trackAddToCart.mockReset();
});

describe("AddToCartButton", () => {
  it("confirms the press for 2 s, then resets", () => {
    vi.useFakeTimers();
    const onAdd = vi.fn();
    render(
      <AddToCartButton
        productId="0706016001"
        productName="Ribbed knit cardigan"
        onAdd={onAdd}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Add to cart" }));
    expect(onAdd).toHaveBeenCalledOnce();
    expect(screen.getByRole("button")).toHaveTextContent("Added to cart");
    expect(screen.getByRole("status")).toHaveTextContent(
      "Ribbed knit cardigan added to cart",
    );

    act(() => vi.advanceTimersByTime(2000));
    expect(screen.getByRole("button")).toHaveTextContent(/^Add to cart$/);
  });

  it("sends an add_to_cart event for the product", () => {
    render(
      <AddToCartButton
        productId="0706016001"
        productName="Ribbed knit cardigan"
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Add to cart" }));
    expect(trackAddToCart).toHaveBeenCalledExactlyOnceWith("0706016001");
  });
});
