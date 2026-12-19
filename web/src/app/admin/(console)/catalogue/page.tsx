import type { Metadata } from "next";
import { Suspense } from "react";

import { Catalogue, CatalogueSkeleton } from "@/components/admin";
import { parseCatalogueQuery } from "@/lib/admin-catalogue";

export const metadata: Metadata = { title: "Catalogue · ShelfSense admin" };

// /admin/catalogue, for example /admin/catalogue?q=knit&category=Shoes&page=2.
// The filters are read from the address; a placeholder shows until the API
// has answered with that one page of products.
export default function AdminCataloguePage({
  searchParams,
}: PageProps<"/admin/catalogue">) {
  return (
    <Suspense fallback={<CatalogueSkeleton />}>
      <Products searchParams={searchParams} />
    </Suspense>
  );
}

async function Products({
  searchParams,
}: {
  searchParams: PageProps<"/admin/catalogue">["searchParams"];
}) {
  return <Catalogue query={parseCatalogueQuery(await searchParams)} />;
}
