"use client";

// Keeps the cart in the browser's localStorage, so it survives a page reload
// and is shared by every tab of this store. React components read it with
// useCart(), which re-renders them whenever the cart changes (also when it
// changes in another tab).

import { useSyncExternalStore } from "react";

import {
  cartReducer,
  EMPTY_CART,
  parseCart,
  type CartAction,
  type CartState,
} from "./cart";

export const CART_STORAGE_KEY = "shelfsense_cart";

const listeners = new Set<() => void>();

// The last text read from storage and the cart made from it. useSyncExternalStore
// needs the same object back while nothing changed, or it renders forever.
let cachedText: string | null | undefined;
let cachedCart: CartState = EMPTY_CART;

function readText(): string | null {
  try {
    return window.localStorage.getItem(CART_STORAGE_KEY);
  } catch {
    return null; // storage switched off (some private windows)
  }
}

function snapshot(): CartState {
  const text = readText();
  if (text !== cachedText) {
    cachedText = text;
    cachedCart = parseCart(text);
  }
  return cachedCart;
}

function notify(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  // Another tab saved the cart: show the new one here too.
  const onStorage = (event: StorageEvent) => {
    if (event.key === CART_STORAGE_KEY || event.key === null) listener();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

/** Changes the cart (see cartReducer) and saves it. */
export function updateCart(action: CartAction): void {
  const before = snapshot();
  const after = cartReducer(before, action);
  if (after === before) return;
  const text = JSON.stringify(after);
  try {
    window.localStorage.setItem(CART_STORAGE_KEY, text);
  } catch {
    // Can't save (storage full or switched off): keep it for this page only.
  }
  // If saving failed, storage still holds the old text: matching it to the new
  // cart keeps the change on screen until the page is reloaded.
  cachedText = readText();
  cachedCart = after;
  notify();
}

/**
 * The cart, or null while the page is still being drawn on the server and the
 * browser hasn't read localStorage yet (show a placeholder then, not
 * "Your cart is empty").
 */
export function useCart(): CartState | null {
  return useSyncExternalStore<CartState | null>(
    subscribe,
    snapshot,
    () => null,
  );
}

/** Forgets the cached cart; tests call this between cases. */
export function resetCartStoreForTests(): void {
  cachedText = undefined;
  cachedCart = EMPTY_CART;
  listeners.clear();
}
