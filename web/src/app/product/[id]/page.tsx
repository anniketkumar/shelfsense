import { Suspense } from "react";

import {
  BackLink,
  ProductDetails,
  ProductDetailsSkeleton,
  SimilarItems,
  SimilarItemsSkeleton,
} from "@/components/product";
import { DemoCustomerMenu, DemoCustomerMenuSkeleton } from "@/components/store";
import { StoreShell } from "@/components/ui";

// Product page: /product/<id>. Like the home page, the frame shows straight
// away and each part fills in inside its own Suspense box: the product first,
// then "Similar items", which never holds up the product.
export default function ProductPage({ params }: PageProps<"/product/[id]">) {
  const id = params.then((p) => p.id);
  return (
    <StoreShell
      actions={
        <Suspense fallback={<DemoCustomerMenuSkeleton />}>
          <DemoCustomerMenu />
        </Suspense>
      }
    >
      <div className="mb-6 lg:mb-7">
        <BackLink />
      </div>
      <Suspense fallback={<ProductDetailsSkeleton />}>
        <WithId id={id} render={(value) => <ProductDetails id={value} />} />
      </Suspense>
      <Suspense fallback={<SimilarItemsSkeleton />}>
        <WithId id={id} render={(value) => <SimilarItems id={value} />} />
      </Suspense>
    </StoreShell>
  );
}

// Waits for the id from the address inside a Suspense box (Next.js wants
// anything that depends on the request read there).
async function WithId({
  id,
  render,
}: {
  id: Promise<string>;
  render: (id: string) => React.ReactNode;
}) {
  return render(await id);
}
