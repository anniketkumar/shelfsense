import { RecRow } from "@/components/ui";
import { TrackedProductCard } from "@/components/store";
import { currentCustomerId } from "@/lib/current-customer";
import { loadRecommendations } from "@/lib/home-data";

const TITLE = "You might also like";

/**
 * "You might also like" under the cart: a recommended list for the demo
 * customer (POST /v1/recommend), with clicks sent back like on the home page.
 * If the API fails, the row is simply left out: the cart still works.
 */
export async function YouMightAlsoLike() {
  const served = await loadRecommendations(await currentCustomerId());
  if (!served || served.items.length === 0) return null;
  return (
    <RecRow title={TITLE}>
      {served.items.map((item) => (
        <TrackedProductCard
          key={item.product_id}
          requestId={served.requestId}
          product={item.product}
          exploring={item.is_exploration}
        />
      ))}
    </RecRow>
  );
}

/** Placeholder cards while the row loads. */
export function YouMightAlsoLikeSkeleton() {
  return <RecRow title={TITLE} loading />;
}
