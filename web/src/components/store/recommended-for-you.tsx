import { io } from "next/cache";

import { ProductCard, RecRow } from "@/components/ui";
import { call, type Schemas } from "@/lib/api/client";
import { serverApi } from "@/lib/api/server";
import { currentCustomerId } from "@/lib/current-customer";

const TITLE = "Recommended for you";

async function loadRecommendations(
  customerId: string | null,
): Promise<Schemas["RecommendResponse"] | null> {
  try {
    return await call(
      serverApi().POST("/v1/recommend", {
        body: {
          // No customer_id for a new visitor, so the API shows cold-start picks.
          ...(customerId ? { customer_id: customerId } : {}),
          k: 12,
          context: { ts: new Date().toISOString(), channel: "web" },
        },
      }),
    );
  } catch {
    return null;
  }
}

/**
 * "Recommended for you": 12 items from POST /v1/recommend for the demo customer
 * in the cookie, or for a new visitor. The full home page (trending row,
 * exploration toggle, fallback list) is built on top of this later.
 */
export async function RecommendedForYou() {
  const customerId = await currentCustomerId();
  // An API call follows: make it for each visit, never at build time.
  await io();
  const result = await loadRecommendations(customerId);

  if (!result) {
    return (
      <section aria-label={TITLE} className="mb-12">
        <h2 className="text-[22px] font-semibold tracking-tight">{TITLE}</h2>
        <p className="text-muted mt-1 text-sm">
          Recommendations can&apos;t be loaded right now.
        </p>
      </section>
    );
  }

  return (
    <RecRow
      title={TITLE}
      subtitle={
        customerId
          ? "Picked from this customer's past orders"
          : "Popular picks for a first visit"
      }
    >
      {result.items.map((item) => (
        <ProductCard
          key={item.product_id}
          product={item.product}
          exploring={item.is_exploration}
        />
      ))}
    </RecRow>
  );
}

/** Placeholder cards while the recommendations load. */
export function RecommendedForYouSkeleton() {
  return <RecRow title={TITLE} loading />;
}
