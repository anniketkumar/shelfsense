import Link from "next/link";
import { Suspense } from "react";

import { DemoCustomerMenu, DemoCustomerMenuSkeleton } from "@/components/store";
import { StoreShell } from "@/components/ui";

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
      <section className="bg-hero mx-auto my-6 max-w-[560px] rounded-[22px] px-6 py-12 text-center sm:px-10">
        <p className="text-muted mb-2 text-xs font-medium">404</p>
        <h1 className="text-[26px] leading-tight font-semibold tracking-tight">
          We can&apos;t find that product
        </h1>
        <p className="text-muted mt-3 text-sm">
          The link may be wrong, or the product is no longer sold.
        </p>
        <Link
          href="/"
          className="bg-navy mt-7 inline-flex h-11 items-center rounded-full px-6 text-sm font-medium text-white hover:opacity-90"
        >
          Back to the store
        </Link>
      </section>
    </StoreShell>
  );
}
