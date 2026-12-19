import { Suspense } from "react";

import {
  DemoCustomerMenu,
  DemoCustomerMenuSkeleton,
  HomeHero,
  HomeHeroSkeleton,
  RecommendedForYou,
  RecommendedForYouSkeleton,
  Trending,
  TrendingSkeleton,
} from "@/components/store";
import { StoreShell } from "@/components/ui";

// Home page. Each part that reads the cookie or calls the API waits inside its
// own Suspense box: the page frame shows straight away with grey placeholder
// cards, and each row fills in as soon as its data arrives.
export default function Home() {
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <Suspense fallback={<HomeHeroSkeleton />}>
        <HomeHero />
      </Suspense>
      <Suspense fallback={<RecommendedForYouSkeleton />}>
        <RecommendedForYou />
      </Suspense>
      <Suspense fallback={<TrendingSkeleton />}>
        <Trending />
      </Suspense>
    </StoreShell>
  );
}
