"use client";

import { useEffect, useState } from "react";

import type { CartProduct } from "@/lib/cart";
import { updateCart } from "@/lib/cart-store";
import { trackAddToCart } from "@/lib/track";

const CONFIRM_MS = 2000;

type AddToCartButtonProps = {
  /** The product to put in the cart, with what the cart page shows about it. */
  product: CartProduct;
};

/**
 * The navy "Add to cart" button. A press puts one of the product in this
 * browser's cart (src/lib/cart-store.ts) and says "Added to cart" for 2 s.
 * If the shopper opened this product from a recommended list, the press is
 * also sent as an "add_to_cart" event for that list (src/lib/track.ts).
 */
export function AddToCartButton({ product }: AddToCartButtonProps) {
  const [added, setAdded] = useState(false);

  useEffect(() => {
    if (!added) return;
    const timer = setTimeout(() => setAdded(false), CONFIRM_MS);
    return () => clearTimeout(timer);
  }, [added]);

  return (
    <>
      <button
        type="button"
        onClick={() => {
          trackAddToCart(product.productId);
          updateCart({ type: "add", product });
          setAdded(true);
        }}
        className="bg-navy h-[52px] w-full rounded-full text-sm font-medium text-white transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-navy"
      >
        {added ? "Added to cart ✓" : "Add to cart"}
      </button>
      {/* Read out by screen readers when the text changes. */}
      <p role="status" className="sr-only">
        {added ? `${product.name} added to cart` : ""}
      </p>
    </>
  );
}
