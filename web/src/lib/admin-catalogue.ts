// Helpers for the admin catalogue page (/admin/catalogue). Pure functions with
// no API calls, so the page, the filter bar (a browser component) and the
// tests can all use them.
//
// The filters live in the address, for example
//   /admin/catalogue?q=knit&category=Garment+Upper+body&page=3
// so a filtered page can be bookmarked, shared, reloaded or reached with the
// browser's Back button.

/** Products per page (the approved mockup shows 10 rows). */
export const PAGE_SIZE = 10;

/** The longest search the API accepts (q maxLength in docs/openapi.yaml). */
export const MAX_QUERY_LENGTH = 100;

/**
 * The catalogue's categories: H&M's "product groups", which the database
 * stores as products.category. The API has no route that lists them, so they
 * are written out here, the biggest groups first.
 */
export const CATEGORIES = [
  "Garment Upper body",
  "Garment Lower body",
  "Garment Full body",
  "Accessories",
  "Underwear",
  "Shoes",
  "Swimwear",
  "Socks & Tights",
  "Nightwear",
  "Underwear/nightwear",
  "Bags",
  "Cosmetic",
  "Items",
  "Furniture",
  "Garment and Shoe care",
  "Stationery",
  "Interior textile",
  "Fun",
  "Unknown",
] as const;

export type CatalogueQuery = {
  /** Text search on the product name; "" means no search. */
  q: string;
  /** One of CATEGORIES; "" means all categories. */
  category: string;
  /** Page number, starting at 1. */
  page: number;
};

type SearchParams = Record<string, string | string[] | undefined>;

const first = (value: string | string[] | undefined): string =>
  (Array.isArray(value) ? value[0] : value) ?? "";

/**
 * Reads the filters from the address. Anything odd falls back to the default
 * instead of failing: an unknown category means all categories, and a page
 * that is not a whole number of at least 1 means page 1.
 */
export function parseCatalogueQuery(params: SearchParams): CatalogueQuery {
  const q = first(params.q).trim().slice(0, MAX_QUERY_LENGTH);
  const rawCategory = first(params.category);
  const category = (CATEGORIES as readonly string[]).includes(rawCategory)
    ? rawCategory
    : "";
  const rawPage = first(params.page);
  const page = /^[1-9]\d{0,6}$/.test(rawPage) ? Number(rawPage) : 1;
  return { q, category, page };
}

/**
 * The address of a catalogue page. Defaults are left out, so the plain
 * catalogue is just /admin/catalogue.
 */
export function catalogueHref(query: CatalogueQuery): string {
  const params = new URLSearchParams();
  if (query.q) params.set("q", query.q);
  if (query.category) params.set("category", query.category);
  if (query.page > 1) params.set("page", String(query.page));
  const search = params.toString();
  return search ? `/admin/catalogue?${search}` : "/admin/catalogue";
}

/** How many pages `total` products fill (at least 1, so page 1 always exists). */
export function lastPage(total: number, pageSize = PAGE_SIZE): number {
  return Math.max(1, Math.ceil(total / pageSize));
}

/**
 * The page buttons to show: the first and last page, and the current page
 * with one neighbour on each side. "gap" marks skipped pages (drawn as "…").
 * For example page 1 of 10,555 gives [1, 2, "gap", 10555].
 */
export function pageList(current: number, last: number): (number | "gap")[] {
  const wanted = new Set([1, current - 1, current, current + 1, last]);
  const pages = [...wanted]
    .filter((p) => p >= 1 && p <= last)
    .sort((a, b) => a - b);
  const out: (number | "gap")[] = [];
  pages.forEach((p, i) => {
    const previous = pages[i - 1];
    if (previous !== undefined && p - previous === 2) out.push(previous + 1);
    else if (previous !== undefined && p - previous > 2) out.push("gap");
    out.push(p);
  });
  return out;
}

/** "Showing 11–20 of 105,542" (or "No products" when nothing matches). */
export function showingText(page: number, total: number): string {
  if (total === 0) return "No products";
  const from = (page - 1) * PAGE_SIZE + 1;
  if (from > total) return `Showing 0 of ${total.toLocaleString("en-US")}`;
  const to = Math.min(page * PAGE_SIZE, total);
  return `Showing ${from.toLocaleString("en-US")}–${to.toLocaleString("en-US")} of ${total.toLocaleString("en-US")}`;
}

// Written out instead of Intl, whose British month names changed ("Sept").
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");

/** "2020-09-12T00:00:00Z" -> "12 Sep 2020" (the day the product was first sold, UTC). */
export function formatAdded(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "–";
  const dd = String(date.getUTCDate()).padStart(2, "0");
  return `${dd} ${MONTHS[date.getUTCMonth()]} ${date.getUTCFullYear()}`;
}
