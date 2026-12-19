"use client";

import { ProductCard, type ProductSummary } from "@/components/ui";
import { trackClick } from "@/lib/track";

type TrackedProductCardProps = {
  /** The id of the recommended list this card is part of. */
  requestId: string;
  product: ProductSummary;
  exploring?: boolean;
};

/**
 * A product card in a recommended list. A click sends a "click" event with
 * the list's request_id (src/lib/track.ts) before the product page opens.
 */
export function TrackedProductCard({
  requestId,
  product,
  exploring,
}: TrackedProductCardProps) {
  return (
    <ProductCard
      product={product}
      exploring={exploring}
      onSelect={() => trackClick(requestId, product.id)}
    />
  );
}
