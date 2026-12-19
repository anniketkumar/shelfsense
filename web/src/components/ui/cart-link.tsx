"use client";

import Link from "next/link";

import { cartCount } from "@/lib/cart";
import { useCart } from "@/lib/cart-store";

/**
 * The round cart button in the header. The terracotta badge shows how many
 * items are in this browser's cart, unless a fixed `count` is given.
 */
export function CartLink({ count }: { count?: number }) {
  const cart = useCart();
  const shown = count ?? (cart ? cartCount(cart) : 0);
  return (
    <Link
      href="/cart"
      aria-label={
        shown > 0 ? `Cart, ${shown} item${shown === 1 ? "" : "s"}` : "Cart"
      }
      className="relative flex size-[42px] shrink-0 items-center justify-center rounded-full border border-[#e2dcd2] bg-white"
    >
      <svg
        viewBox="0 0 24 24"
        className="size-[18px]"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.8}
        aria-hidden="true"
      >
        <path d="M5 8h14l-1 12H6z" />
        <path d="M9 8V6a3 3 0 0 1 6 0v2" />
      </svg>
      {shown > 0 && (
        <b className="bg-terra absolute -top-1 -right-1 flex size-[18px] items-center justify-center rounded-full text-[10px] text-white">
          {shown > 9 ? "9+" : shown}
        </b>
      )}
    </Link>
  );
}
