"use client";

import { useEffect, useState } from "react";

const CONFIRM_MS = 2000;

type AddToCartButtonProps = {
  productName: string;
  /**
   * What adding does. The cart (issue #56) and event tracking (issue #55)
   * plug in here; until then the button only confirms the press.
   */
  onAdd?: () => void;
};

/** The navy "Add to cart" button. Says "Added to cart" for 2 s after a press. */
export function AddToCartButton({ productName, onAdd }: AddToCartButtonProps) {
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
