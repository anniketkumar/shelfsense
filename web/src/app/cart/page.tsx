import type { Metadata } from "next";
import { Suspense } from "react";

import {
  CartView,
  YouMightAlsoLike,
  YouMightAlsoLikeSkeleton,
} from "@/components/cart";
import { DemoCustomerMenu, DemoCustomerMenuSkeleton } from "@/components/store";
import { StoreShell } from "@/components/ui";

export const metadata: Metadata = { title: "Your cart · ShelfSense" };

// Cart page: /cart. The cart itself is kept in this browser (src/lib/cart-store.ts),
// so it is drawn in the browser; the recommendations under it come from the API.
export default function CartPage() {
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <CartView />
      <Suspense fallback={<YouMightAlsoLikeSkeleton />}>
        <YouMightAlsoLike />
      </Suspense>
    </StoreShell>
  );
}
