"use client";

import Link from "next/link";

import type { components } from "@/lib/api/schema";

import { formatPrice } from "./format";
import { ProductImage } from "./product-image";

export type ProductSummary = components["schemas"]["ProductSummary"];

type ProductCardProps = {
  product: ProductSummary;
  /** Shown under the name. The full product has a colour; a summary only has its category. */
  subtitle?: string;
  /** Colour name, used to tint the placeholder picture. */
  colour?: string | null;
  /** True when the bandit picked this item to explore: shows the "Exploring" tag. */
  exploring?: boolean;
  /** Called when the card is clicked, before the link opens (used to log a click event). */
  onSelect?: (product: ProductSummary) => void;
};

export function ProductCard({
  product,
  subtitle,
  colour,
  exploring = false,
  onSelect,
}: ProductCardProps) {
  return (
    <Link
      href={`/product/${product.id}`}
      onClick={() => onSelect?.(product)}
      className="group block rounded-2xl focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-navy"
    >
      <div className="relative">
        <ProductImage
          category={product.category}
          colour={colour}
          className="aspect-[3/4] rounded-2xl transition-opacity group-hover:opacity-90"
        />
        {exploring && (
          <span
            data-exploring-tag=""
            className="bg-terra absolute top-2.5 left-2.5 rounded-full px-2.5 py-1 text-[11px] font-medium text-white"
          >
            Exploring
          </span>
        )}
      </div>
      <p className="mt-2.5 truncate text-[13px] font-medium">{product.name}</p>
      <div className="text-muted flex justify-between gap-2 text-xs">
        <span className="truncate">{subtitle ?? product.category}</span>
        <span className="text-ink font-medium">
          {formatPrice(product.price)}
        </span>
      </div>
    </Link>
  );
}
