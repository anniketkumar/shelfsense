import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { CartProduct } from "./cart";
import {
  CART_STORAGE_KEY,
  resetCartStoreForTests,
  updateCart,
  useCart,
} from "./cart-store";

const cardigan: CartProduct = {
  productId: "0706016001",
  name: "Ribbed knit cardigan",
  category: "Garment Upper body",
  colour: "Black",
  price: 34.99,
};

afterEach(() => {
  window.localStorage.clear();
  resetCartStoreForTests();
});

describe("cart store", () => {
  it("saves changes to localStorage and re-renders readers", () => {
    const { result } = renderHook(() => useCart());
    expect(result.current).toEqual({ lines: [] });

    act(() => updateCart({ type: "add", product: cardigan }));
    expect(result.current?.lines).toEqual([{ ...cardigan, quantity: 1 }]);
    expect(JSON.parse(window.localStorage.getItem(CART_STORAGE_KEY)!)).toEqual(
      result.current,
    );
  });

  it("starts from the cart saved earlier", () => {
    window.localStorage.setItem(
      CART_STORAGE_KEY,
      JSON.stringify({ lines: [{ ...cardigan, quantity: 2 }] }),
    );
    const { result } = renderHook(() => useCart());
    expect(result.current?.lines[0]?.quantity).toBe(2);
  });

  it("follows changes made in another tab", () => {
    const { result } = renderHook(() => useCart());
    act(() => {
      const text = JSON.stringify({ lines: [{ ...cardigan, quantity: 4 }] });
      window.localStorage.setItem(CART_STORAGE_KEY, text);
      window.dispatchEvent(
        new StorageEvent("storage", { key: CART_STORAGE_KEY, newValue: text }),
      );
    });
    expect(result.current?.lines[0]?.quantity).toBe(4);
  });
});
