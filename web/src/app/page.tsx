import { Suspense } from "react";

import {
  DemoCustomerMenu,
  DemoCustomerMenuSkeleton,
  RecommendedForYou,
  RecommendedForYouSkeleton,
} from "@/components/store";
import { StoreShell } from "@/components/ui";

// Home page. Both parts read the demo customer cookie, so each waits inside its
// own Suspense box and the rest of the page shows straight away.
export default function Home() {
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <Suspense fallback={<RecommendedForYouSkeleton />}>
        <RecommendedForYou />
      </Suspense>
    </StoreShell>
  );
}
