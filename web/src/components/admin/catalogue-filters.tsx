"use client";

import { useRouter } from "next/navigation";

import {
  CATEGORIES,
  MAX_QUERY_LENGTH,
  catalogueHref,
  type CatalogueQuery,
} from "@/lib/admin-catalogue";

const FIELD =
  "border-line h-11 rounded-box border bg-white px-4 text-[13px] text-ink focus:border-navy focus:outline-none";

// The search box and category menu above the catalogue table. Searching (Enter)
// or picking a category goes to a new address with the filters in it and page 1,
// so the filters are always in the URL. Without JavaScript the form still works:
// the browser sends the same fields as ?q=...&category=...
export function CatalogueFilters({ query }: { query: CatalogueQuery }) {
  const router = useRouter();

  function go(form: HTMLFormElement) {
    const data = new FormData(form);
    router.push(
      catalogueHref({
        q: String(data.get("q") ?? "")
          .trim()
          .slice(0, MAX_QUERY_LENGTH),
        category: String(data.get("category") ?? ""),
        page: 1,
      }),
    );
  }

  return (
    <form
      role="search"
      action="/admin/catalogue"
      onSubmit={(e) => {
        e.preventDefault();
        go(e.currentTarget);
      }}
      className="mb-4 flex flex-wrap gap-3"
    >
      <label className="relative min-w-[240px] flex-1 sm:max-w-[340px]">
        <span className="sr-only">Search by product name</span>
        <svg
          viewBox="0 0 24 24"
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 left-4 h-4 w-4 -translate-y-1/2 text-[#9a9a9a]"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
        >
          <circle cx="11" cy="11" r="7" />
          <path d="m20 20-3.5-3.5" strokeLinecap="round" />
        </svg>
        <input
          type="search"
          name="q"
          defaultValue={query.q}
          maxLength={MAX_QUERY_LENGTH}
          placeholder="Search by product name"
          className={`${FIELD} w-full pl-10`}
        />
      </label>
      <label>
        <span className="sr-only">Category</span>
        <select
          name="category"
          defaultValue={query.category}
          onChange={(e) => e.currentTarget.form?.requestSubmit()}
          className={`${FIELD} min-w-[200px] pr-8`}
        >
          <option value="">All categories</option>
          {CATEGORIES.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </label>
      <button type="submit" className="sr-only">
        Search
      </button>
    </form>
  );
}
