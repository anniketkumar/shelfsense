import { describe, expect, it } from "vitest";

import {
  cartCount,
  cartReducer,
  cartSubtotal,
  EMPTY_CART,
  MAX_QUANTITY,
  parseCart,
  type CartProduct,
  type CartState,
} from "./cart";

const cardigan: CartProduct = {
  productId: "0706016001",
  name: "Ribbed knit cardigan",
  category: "Garment Upper body",
  colour: "Black",
  price: 34.99,
};
const trousers: CartProduct = {
  productId: "0599580017",
  name: "Wide-leg trousers",
  category: "Garment Lower body",
  colour: "Beige",
  price: 29.99,
};

function cartOf(...products: CartProduct[]): CartState {
  return products.reduce(
    (state, product) => cartReducer(state, { type: "add", product }),
    EMPTY_CART,
  );
}

describe("cartReducer: add", () => {
  it("adds a new product as a row with quantity 1", () => {
    const state = cartReducer(EMPTY_CART, { type: "add", product: cardigan });
    expect(state.lines).toEqual([{ ...cardigan, quantity: 1 }]);
  });

  it("adding the same product again adds one to its row", () => {
    const state = cartOf(cardigan, trousers, cardigan);
    expect(state.lines.map((l) => [l.productId, l.quantity])).toEqual([
      [cardigan.productId, 2],
      [trousers.productId, 1],
    ]);
  });

  it("refreshes the name and price when added again", () => {
    const state = cartReducer(cartOf(cardigan), {
      type: "add",
      product: { ...cardigan, price: 24.99 },
    });
    expect(state.lines[0]).toMatchObject({ price: 24.99, quantity: 2 });
  });

  it(`stops at ${MAX_QUANTITY} of one product`, () => {
    let state = EMPTY_CART;
    for (let i = 0; i < MAX_QUANTITY + 3; i++) {
      state = cartReducer(state, { type: "add", product: cardigan });
    }
    expect(state.lines[0]!.quantity).toBe(MAX_QUANTITY);
    // At the limit nothing changes, so the same object comes back.
    expect(cartReducer(state, { type: "add", product: cardigan })).toBe(state);
  });

  it("never changes the cart it was given", () => {
    const before = cartOf(cardigan);
    const copy = structuredClone(before);
    cartReducer(before, { type: "add", product: cardigan });
    cartReducer(before, { type: "add", product: trousers });
    expect(before).toEqual(copy);
  });
});

describe("cartReducer: setQuantity", () => {
  it("sets the quantity of one row only", () => {
    const state = cartReducer(cartOf(cardigan, trousers), {
      type: "setQuantity",
      productId: trousers.productId,
      quantity: 3,
    });
    expect(state.lines.map((l) => l.quantity)).toEqual([1, 3]);
  });

  it("removes the row when set below 1", () => {
    for (const quantity of [0, -2]) {
      const state = cartReducer(cartOf(cardigan, trousers), {
        type: "setQuantity",
        productId: cardigan.productId,
        quantity,
      });
      expect(state.lines.map((l) => l.productId)).toEqual([trousers.productId]);
    }
  });

  it(`caps at ${MAX_QUANTITY} and rounds down fractions`, () => {
    const start = cartOf(cardigan);
    const set = (quantity: number) =>
      cartReducer(start, {
        type: "setQuantity",
        productId: cardigan.productId,
        quantity,
      }).lines[0]!.quantity;
    expect(set(99)).toBe(MAX_QUANTITY);
    expect(set(2.7)).toBe(2);
  });

  it("ignores unknown products, NaN and no-op changes", () => {
    const start = cartOf(cardigan);
    for (const action of [
      { productId: "nope", quantity: 2 },
      { productId: cardigan.productId, quantity: Number.NaN },
      { productId: cardigan.productId, quantity: 1 },
    ]) {
      expect(cartReducer(start, { type: "setQuantity", ...action })).toBe(
        start,
      );
    }
  });
});

describe("cartReducer: remove and clear", () => {
  it("removes a row and keeps the others in order", () => {
    const state = cartReducer(cartOf(cardigan, trousers), {
      type: "remove",
      productId: cardigan.productId,
    });
    expect(state.lines.map((l) => l.productId)).toEqual([trousers.productId]);
  });

  it("removing an unknown product changes nothing", () => {
    const start = cartOf(cardigan);
    expect(cartReducer(start, { type: "remove", productId: "nope" })).toBe(
      start,
    );
  });

  it("clear empties the cart", () => {
    expect(cartReducer(cartOf(cardigan, trousers), { type: "clear" })).toEqual(
      EMPTY_CART,
    );
    expect(cartReducer(EMPTY_CART, { type: "clear" })).toBe(EMPTY_CART);
  });
});

describe("cartCount and cartSubtotal", () => {
  it("count adds up quantities", () => {
    expect(cartCount(EMPTY_CART)).toBe(0);
    expect(cartCount(cartOf(cardigan, cardigan, trousers))).toBe(3);
  });

  it("subtotal is exact to the cent", () => {
    expect(cartSubtotal(EMPTY_CART)).toBe(0);
    expect(cartSubtotal(cartOf(cardigan, trousers))).toBe(64.98);
    const three = cartReducer(cartOf(cardigan), {
      type: "setQuantity",
      productId: cardigan.productId,
      quantity: 3,
    });
    // 3 x 34.99 in floating point is 104.97000000000001.
    expect(cartSubtotal(three)).toBe(104.97);
  });
});

describe("parseCart", () => {
  it("reads back what the store saved", () => {
    const cart = cartOf(cardigan, trousers, trousers);
    expect(parseCart(JSON.stringify(cart))).toEqual(cart);
  });

  it("gives an empty cart for missing or broken text", () => {
    for (const text of [null, "", "{", "[]", "42", '{"lines":"x"}']) {
      expect(parseCart(text)).toBe(EMPTY_CART);
    }
  });

  it("drops broken rows and repeated products, and caps quantities", () => {
    const good = { ...cardigan, quantity: 50 };
    const text = JSON.stringify({
      lines: [
        good,
        { ...trousers, quantity: 0 },
        { ...trousers, price: "29.99", quantity: 1 },
        { ...trousers, productId: "", quantity: 1 },
        { ...cardigan, quantity: 1 },
        null,
      ],
    });
    expect(parseCart(text)).toEqual({
      lines: [{ ...cardigan, quantity: MAX_QUANTITY }],
    });
  });
});
