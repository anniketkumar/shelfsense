import { ProductCard, RecRow } from "@/components/ui";
import { currentCustomerId } from "@/lib/current-customer";
import { loadRecommendations, loadTrending } from "@/lib/home-data";

import { ExplorationPicks, ExplorationToggle } from "./exploration-picks";
import { FallbackSections } from "./fallback-sections";
import { TrackedProductCard } from "./tracked-product-card";

const TITLE = "Recommended for you";

/**
 * "Recommended for you": 12 items from POST /v1/recommend for the demo customer
 * in the cookie, or for a new visitor. A click on one of them is sent back to
 * the API so the bandit learns (the best-seller fallback is not tracked). If the API fails or is too slow, the
 * row falls back to the store's best sellers, and if even those can't be
 * loaded, to links to the store sections.
 */
export async function RecommendedForYou() {
  const customerId = await currentCustomerId();
  // Asked for at the same time, so a failed recommendation doesn't have to
  // wait for a second call. The Trending row reuses the same answer.
  const trending = loadTrending();
  const served = await loadRecommendations(customerId);

  if (served && served.items.length > 0) {
    return (
      <ExplorationPicks>
        <RecRow
          title={TITLE}
          subtitle={
            customerId
              ? "Picked from this customer's past orders"
              : "Popular picks for a first visit"
          }
          action={<ExplorationToggle />}
        >
          {served.items.map((item) => (
            <TrackedProductCard
              key={item.product_id}
              requestId={served.requestId}
              product={item.product}
              exploring={item.is_exploration}
            />
          ))}
        </RecRow>
      </ExplorationPicks>
    );
  }

  const fallback = await trending;
  if (fallback && fallback.length > 0) {
    return (
      <RecRow
        title={TITLE}
        subtitle="Personal picks can't be loaded right now, so here are the store's best sellers"
      >
        {fallback.map((item) => (
          <ProductCard key={item.product.id} product={item.product} />
        ))}
      </RecRow>
    );
  }

  return (
    <section aria-label={TITLE} className="mb-12">
      <h2 className="text-[22px] font-semibold tracking-tight">{TITLE}</h2>
      <p className="text-muted mb-4 text-xs">
        Products can&apos;t be loaded right now. Browse a section instead.
      </p>
      <FallbackSections />
    </section>
  );
}

/** Placeholder cards while the recommendations load. */
export function RecommendedForYouSkeleton() {
  return <RecRow title={TITLE} loading />;
}
