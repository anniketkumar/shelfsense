// The shopping cart's rules, as plain functions with no React or browser code,
// so they are easy to test (cart.test.ts). The cart lives only in this browser
// (see cart-store.ts): there is no checkout, and "Add to cart" matters to the
// recommender only as an engagement signal.

/** What the cart needs to know about a product to show it without the API. */
export type CartProduct = {
  productId: string;
  name: string;
  category: string;
  colour: string;
  price: number;
};

/** One row of the cart: a product and how many of it. */
export type CartLine = CartProduct & { quantity: number };

/** The whole cart. Rows keep the order they were first added in. */
export type CartState = { lines: CartLine[] };

/** At most this many of one product, like a real shop's limit. */
export const MAX_QUANTITY = 10;

export const EMPTY_CART: CartState = { lines: [] };

export type CartAction =
  | { type: "add"; product: CartProduct }
  | { type: "setQuantity"; productId: string; quantity: number }
  | { type: "remove"; productId: string }
  | { type: "clear" };

/**
 * Works out the next cart from the current one and an action. It never
 * changes `state` itself; it returns a new object (or the same one when
 * nothing changes), which is what React needs to notice the change.
 */
export function cartReducer(state: CartState, action: CartAction): CartState {
  switch (action.type) {
    case "add": {
      const existing = state.lines.find(
        (line) => line.productId === action.product.productId,
      );
      if (!existing) {
        return { lines: [...state.lines, { ...action.product, quantity: 1 }] };
      }
      if (existing.quantity >= MAX_QUANTITY) return state;
      // Adding again: one more, and the name/price are refreshed in case they changed.
      return {
        lines: state.lines.map((line) =>
          line === existing
            ? { ...action.product, quantity: line.quantity + 1 }
            : line,
        ),
      };
    }
    case "setQuantity": {
      const quantity = Math.floor(action.quantity);
      if (!Number.isFinite(quantity)) return state;
      // Going below 1 (the "-" button on a single item) removes the row.
      if (quantity < 1) {
        return cartReducer(state, {
          type: "remove",
          productId: action.productId,
        });
      }
      const clamped = Math.min(quantity, MAX_QUANTITY);
      const line = state.lines.find((l) => l.productId === action.productId);
      if (!line || line.quantity === clamped) return state;
      return {
        lines: state.lines.map((l) =>
          l === line ? { ...l, quantity: clamped } : l,
        ),
      };
    }
    case "remove": {
      const lines = state.lines.filter((l) => l.productId !== action.productId);
      return lines.length === state.lines.length ? state : { lines };
    }
    case "clear":
      return state.lines.length === 0 ? state : EMPTY_CART;
  }
}

/** How many items in total (2 of one product count as 2): the header badge. */
export function cartCount(state: CartState): number {
  return state.lines.reduce((sum, line) => sum + line.quantity, 0);
}

/**
 * Price of everything in the cart. Worked out in cents, so 3 x $19.99 is
 * exactly $59.97 and not $59.970000000000006.
 */
export function cartSubtotal(state: CartState): number {
  const cents = state.lines.reduce(
    (sum, line) => sum + Math.round(line.price * 100) * line.quantity,
    0,
  );
  return cents / 100;
}

/**
 * Reads a cart saved as text (by the browser's localStorage). Anything that
 * isn't a valid cart, for example a value edited by hand or saved by an older
 * version, gives an empty cart; broken rows are dropped.
 */
export function parseCart(text: string | null): CartState {
  if (!text) return EMPTY_CART;
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return EMPTY_CART;
  }
  if (!isRecord(data) || !Array.isArray(data.lines)) return EMPTY_CART;
  const seen = new Set<string>();
  const lines: CartLine[] = [];
  for (const row of data.lines) {
    const line = toLine(row);
    if (line && !seen.has(line.productId)) {
      seen.add(line.productId);
      lines.push(line);
    }
  }
  return lines.length === 0 ? EMPTY_CART : { lines };
}

function toLine(row: unknown): CartLine | null {
  if (!isRecord(row)) return null;
  const { productId, name, category, colour, price, quantity } = row;
  if (
    typeof productId !== "string" ||
    productId === "" ||
    typeof name !== "string" ||
    typeof category !== "string" ||
    typeof colour !== "string" ||
    typeof price !== "number" ||
    !Number.isFinite(price) ||
    price < 0 ||
    typeof quantity !== "number" ||
    !Number.isInteger(quantity) ||
    quantity < 1
  ) {
    return null;
  }
  return {
    productId,
    name,
    category,
    colour,
    price,
    quantity: Math.min(quantity, MAX_QUANTITY),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
