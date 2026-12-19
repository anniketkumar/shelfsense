import { ProductCard, RecRow } from "@/components/ui";
import { loadTrending } from "@/lib/home-data";

const TITLE = "Trending";

/**
 * "Trending": the store's best sellers (GET /v1/products/trending). Nothing
 * here depends on the customer. If no list can be loaded the row is left out;
 * the row above already shows a fallback then.
 */
export async function Trending() {
  const items = await loadTrending();
  if (!items || items.length === 0) return null;
  return (
    <RecRow
      title={TITLE}
      subtitle="Most bought across the store in the last two weeks"
    >
      {items.map((item) => (
        <ProductCard key={item.product.id} product={item.product} />
      ))}
    </RecRow>
  );
}

/** Placeholder cards while the trending list loads. */
export function TrendingSkeleton() {
  return <RecRow title={TITLE} loading />;
}
