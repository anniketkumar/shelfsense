import { notFound } from "next/navigation";

import { formatPrice, ProductPhoto } from "@/components/ui";
import { tintFor } from "@/components/ui/product-image";
import { loadProduct } from "@/lib/product-data";

import { AddToCartButton } from "./add-to-cart-button";

/**
 * The top of the product page: picture on the left; category, name, price,
 * colour, "Add to cart" and the article number on the right. An unknown
 * product id shows the 404 page.
 */
export async function ProductDetails({ id }: { id: string }) {
  const result = await loadProduct(id);
  if (result.status === "not_found") notFound();
  if (result.status === "unavailable") return <ProductUnavailable />;

  const { product } = result;
  return (
    <div className="mb-14 grid gap-8 lg:grid-cols-2 lg:gap-14">
      <ProductPhoto
        imageUrl={product.image_url}
        name={product.name}
        category={product.category}
        colour={product.colour}
        className="aspect-[4/3] w-full rounded-[22px] lg:aspect-[4/3.2]"
      />
      <div className="lg:pt-4">
        <p className="text-muted mb-2 text-xs font-medium">
          {product.category}
        </p>
        <h1 className="text-[28px] leading-tight font-semibold tracking-tight sm:text-[32px]">
          {product.name}
        </h1>
        <p className="mt-3 text-xl">{formatPrice(product.price)}</p>

        <p className="mt-7 text-[13px] font-medium">
          Colour: <span className="font-normal">{product.colour}</span>
        </p>
        <span
          aria-hidden="true"
          className="ring-ink mt-3 block size-[34px] rounded-full border-[3px] border-white ring-2"
          style={{ background: tintFor(product.colour)[1] }}
        />

        <div className="mt-7">
          <AddToCartButton
            product={{
              productId: product.id,
              name: product.name,
              category: product.category,
              colour: product.colour,
              price: product.price,
            }}
          />
        </div>

        <dl className="border-line mt-7 rounded-[18px] border bg-white px-5 text-[13px]">
          <div className="border-line flex justify-between gap-4 border-b py-4">
            <dt className="text-muted">Article</dt>
            <dd>{product.id}</dd>
          </div>
          <div className="flex justify-between gap-4 py-4">
            <dt className="text-muted">Product type</dt>
            <dd className="text-right">{product.category}</dd>
          </div>
        </dl>
      </div>
    </div>
  );
}

/** Shown when the API failed: we can't tell if the product exists. */
function ProductUnavailable() {
  return (
    <section className="bg-hero mb-14 rounded-[22px] px-6 py-10 sm:px-9">
      <h1 className="text-[22px] font-semibold tracking-tight">
        This product can&apos;t be loaded right now
      </h1>
      <p className="text-muted mt-2 text-sm">
        The store is having trouble. Refresh the page in a moment.
      </p>
    </section>
  );
}

/** Same layout before the product arrives, so the page doesn't jump. */
export function ProductDetailsSkeleton() {
  return (
    <div
      aria-hidden="true"
      className="mb-14 grid gap-8 lg:grid-cols-2 lg:gap-14"
    >
      <div className="bg-sand aspect-[4/3] w-full animate-pulse rounded-[22px] lg:aspect-[4/3.2]" />
      <div className="space-y-4 lg:pt-4">
        <div className="bg-sand h-3 w-32 animate-pulse rounded-full" />
        <div className="bg-sand h-8 w-3/4 animate-pulse rounded-full" />
        <div className="bg-sand h-5 w-20 animate-pulse rounded-full" />
        <div className="bg-sand mt-8 h-[52px] w-full animate-pulse rounded-full" />
      </div>
    </div>
  );
}
