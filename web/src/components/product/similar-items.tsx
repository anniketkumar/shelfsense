import { ProductCard, RecRow } from "@/components/ui";
import { loadSimilar } from "@/lib/product-data";

const TITLE = "Similar items";
const SUBTITLE = "Items shoppers treat like this one";

/**
 * "Similar items": the product's nearest neighbours from the item tower
 * (GET /v1/products/{id}/similar). A product that never sold has none yet,
 * and the row says so; if the API fails, the row says that instead.
 */
export async function SimilarItems({ id }: { id: string }) {
  const items = await loadSimilar(id);

  if (!items || items.length === 0) {
    return (
      <section aria-label={TITLE} className="mb-12">
        <h2 className="text-[22px] font-semibold tracking-tight">{TITLE}</h2>
        <p className="text-muted mt-1 text-sm">
          {items
            ? "No similar items yet: this product is new, so shoppers haven't bought it alongside others."
            : "Similar items can't be loaded right now."}
        </p>
      </section>
    );
  }

  return (
    <RecRow title={TITLE} subtitle={SUBTITLE}>
      {items.map((item) => (
        <ProductCard key={item.product.id} product={item.product} />
      ))}
    </RecRow>
  );
}

/** Placeholder cards while the similar items load. */
export function SimilarItemsSkeleton() {
  return <RecRow title={TITLE} subtitle={SUBTITLE} loading />;
}
