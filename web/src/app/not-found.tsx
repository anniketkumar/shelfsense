import { Suspense } from "react";

import { DemoCustomerMenu, DemoCustomerMenuSkeleton } from "@/components/store";
import { MessagePanel, StoreShell } from "@/components/ui";

// Shown for any address the site doesn't have, instead of the plain built-in
// 404 page, so the visitor keeps the store header and a way back.
export default function NotFound() {
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <MessagePanel kicker="404" title="We can't find that page">
        The link may be wrong, or the page has moved.
      </MessagePanel>
    </StoreShell>
  );
}
