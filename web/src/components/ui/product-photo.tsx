"use client";

import { useState } from "react";

import { ProductImage } from "./product-image";

type ProductPhotoProps = {
  /** The product's picture. Null when it has none. */
  imageUrl: string | null;
  name: string;
  category: string;
  colour?: string | null;
  className?: string;
};

/**
 * The big picture on the product page. Shows the photo when the product has
 * one, and the drawn placeholder when it has none or the photo fails to load.
 */
export function ProductPhoto({
  imageUrl,
  name,
  category,
  colour,
  className = "",
}: ProductPhotoProps) {
  const [failed, setFailed] = useState(false);

  if (!imageUrl || failed) {
    return (
      <ProductImage
        category={category}
        colour={colour}
        className={className}
        iconClassName="w-[44%]"
      />
    );
  }
  return (
    // A plain <img>: product pictures come from any host, and next/image would
    // need every host listed in the config.
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={imageUrl}
      alt={name}
      onError={() => setFailed(true)}
      className={`object-cover ${className}`}
    />
  );
}
