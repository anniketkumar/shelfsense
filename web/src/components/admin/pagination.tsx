import Link from "next/link";

import {
  catalogueHref,
  pageList,
  type CatalogueQuery,
} from "@/lib/admin-catalogue";

const BUTTON =
  "flex h-8 min-w-8 items-center justify-center rounded-full px-2.5 text-[13px]";

// The page buttons under the catalogue table: previous, page numbers with "…"
// for skipped ones, next. Each is a plain link to the same filters on another
// page, so every page has its own address.
export function Pagination({
  query,
  last,
}: {
  query: CatalogueQuery;
  last: number;
}) {
  const current = Math.min(query.page, last);
  const href = (page: number) => catalogueHref({ ...query, page });
  return (
    <nav
      aria-label="Pages"
      className="border-line flex items-center gap-1 rounded-full border bg-white px-2 py-1.5"
    >
      <Step label="Previous page" href={current > 1 ? href(current - 1) : null}>
        ‹
      </Step>
      {pageList(current, last).map((p, i) =>
        p === "gap" ? (
          <span key={`gap-${i}`} className={`${BUTTON} text-[#9a9a9a]`}>
            …
          </span>
        ) : (
          <Link
            key={p}
            href={href(p)}
            aria-label={`Page ${p}`}
            aria-current={p === query.page ? "page" : undefined}
            className={
              p === query.page
                ? `${BUTTON} bg-navy font-medium text-white`
                : `${BUTTON} hover:text-ink text-[#555]`
            }
          >
            {p.toLocaleString("en-US")}
          </Link>
        ),
      )}
      <Step label="Next page" href={current < last ? href(current + 1) : null}>
        ›
      </Step>
    </nav>
  );
}

// The "‹" and "›" buttons; greyed out (no link) on the first or last page.
function Step({
  label,
  href,
  children,
}: {
  label: string;
  href: string | null;
  children: React.ReactNode;
}) {
  return href === null ? (
    <span
      aria-label={label}
      aria-disabled="true"
      className={`${BUTTON} text-[#cfcac2]`}
    >
      {children}
    </span>
  ) : (
    <Link
      href={href}
      aria-label={label}
      className={`${BUTTON} hover:text-ink text-[#555]`}
    >
      {children}
    </Link>
  );
}
