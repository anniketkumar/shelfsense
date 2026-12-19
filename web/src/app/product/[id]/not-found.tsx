import { Suspense } from "react";

import { DemoCustomerMenu, DemoCustomerMenuSkeleton } from "@/components/store";
import { MessagePanel, StoreShell } from "@/components/ui";

// Shown (with status 404 where possible) when /product/<id> names a product
// the store doesn't have.
export default function ProductNotFound() {
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <MessagePanel kicker="404" title="We can't find that product">
        The link may be wrong, or the product is no longer sold.
      </MessagePanel>
    </StoreShell>
  );
}
