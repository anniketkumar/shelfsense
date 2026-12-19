"use client";

import { useEffect, useState } from "react";

import { trackAddToCart } from "@/lib/track";

const CONFIRM_MS = 2000;

type AddToCartButtonProps = {
  productId: string;
  productName: string;
  /** What adding does. The cart (issue #56) plugs in here. */
  onAdd?: () => void;
};

/**
 * The navy "Add to cart" button. Says "Added to cart" for 2 s after a press.
 * If the shopper opened this product from a recommended list, the press is
 * also sent as an "add_to_cart" event for that list (src/lib/track.ts).
 */
export function AddToCartButton({
  productId,
  productName,
  onAdd,
}: AddToCartButtonProps) {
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
          trackAddToCart(productId);
          onAdd?.();
          setAdded(true);
        }}
        className="bg-navy h-[52px] w-full rounded-full text-sm font-medium text-white transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-navy"
      >
        {added ? "Added to cart ✓" : "Add to cart"}
      </button>
      {/* Read out by screen readers when the text changes. */}
      <p role="status" className="sr-only">
        {added ? `${productName} added to cart` : ""}
      </p>
    </>
  );
}
