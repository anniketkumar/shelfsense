import Link from "next/link";

import {
  DataTable,
  ProductImage,
  Skeleton,
  formatPrice,
  type Column,
} from "@/components/ui";
import {
  catalogueHref,
  formatAdded,
  lastPage,
  showingText,
  type CatalogueQuery,
} from "@/lib/admin-catalogue";
import { loadCatalogue, type ProductPage } from "@/lib/admin-catalogue-data";

import { CatalogueFilters } from "./catalogue-filters";
import { Pagination } from "./pagination";

type Product = ProductPage["items"][number];

const COLUMNS: Column<Product>[] = [
  {
    header: "Product",
    cell: (p) => (
      <div className="flex items-center gap-3">
        <ProductImage
          category={p.category}
          colour={p.colour}
          className="h-10 w-9 shrink-0 rounded-md"
          iconClassName="w-[60%]"
        />
        <span className="font-medium">{p.name}</span>
      </div>
    ),
  },
  { header: "Article", cell: (p) => p.id, className: "text-muted" },
  { header: "Category", cell: (p) => p.category },
  { header: "Colour", cell: (p) => p.colour },
  { header: "Price", cell: (p) => formatPrice(p.price) },
  {
    header: "Added",
    cell: (p) => formatAdded(p.created_at),
    className: "text-muted",
  },
];

// Everything the page shows for one address: product count, filters, table,
// "Showing 1–10 of N" and the page buttons.
export async function Catalogue({ query }: { query: CatalogueQuery }) {
  const result = await loadCatalogue(query);
  const filtered = Boolean(query.q || query.category);
  return (
    <>
      <Header total={result?.total ?? null} filtered={filtered} />
      {/* key: a new address (Back button, a page link) refills the fields. */}
      <CatalogueFilters key={catalogueHref(query)} query={query} />
      {result === null ? (
        <p
          id="catalogue-unavailable"
          className="rounded-box border-terra-tint bg-terra-tint/40 text-terra border px-5 py-3 text-[13px]"
        >
          The catalogue can&apos;t be loaded right now (the API is down or
          slow). Reload the page to try again.
        </p>
      ) : (
        <Results query={query} result={result} />
      )}
    </>
  );
}

function Header({
  total,
  filtered,
}: {
  total: number | null;
  filtered: boolean;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-baseline justify-between gap-4">
      <h1 className="text-[22px] font-semibold tracking-tight">Catalogue</h1>
      {total !== null && (
        <p className="text-muted text-[13px]" id="catalogue-total">
          {total.toLocaleString("en-US")} {filtered ? "matching " : ""}
          {total === 1 ? "product" : "products"}
        </p>
      )}
    </div>
  );
}

function Results({
  query,
  result,
}: {
  query: CatalogueQuery;
  result: ProductPage;
}) {
  const last = lastPage(result.total);
  const pastTheEnd = result.items.length === 0 && query.page > last;
  return (
    <>
      <DataTable
        caption="Products"
        columns={COLUMNS}
        rows={result.items}
        rowKey={(p) => p.id}
        emptyMessage={
          pastTheEnd
            ? `There is no page ${query.page.toLocaleString("en-US")}.`
            : "No products match these filters."
        }
      />
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <p className="text-muted text-[13px]">
          {showingText(query.page, result.total)}
          {pastTheEnd && (
            <>
              {" · "}
              <Link
                href={catalogueHref({ ...query, page: 1 })}
                className="text-navy underline"
              >
                back to page 1
              </Link>
            </>
          )}
        </p>
        {result.total > 0 && <Pagination query={query} last={last} />}
      </div>
    </>
  );
}

export function CatalogueSkeleton() {
  return (
    <>
      <div className="mb-6 flex items-baseline justify-between">
        <h1 className="text-[22px] font-semibold tracking-tight">Catalogue</h1>
      </div>
      <Skeleton className="rounded-box mb-4 h-11 max-w-[560px]" />
      <Skeleton className="rounded-box h-[560px]" />
    </>
  );
}
