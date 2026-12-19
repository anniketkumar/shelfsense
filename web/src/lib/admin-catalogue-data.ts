// What the admin catalogue page asks the API for: one page of products from
// GET /v1/products. The API does the filtering and the paging ("server-side
// pagination"), so the browser only ever gets the 10 rows it shows.
// Runs on the Next.js server only, because the API key must never reach a
// browser (ADR-009).
import "server-only";
import { io } from "next/cache";

import { PAGE_SIZE, type CatalogueQuery } from "./admin-catalogue";
import type { components } from "./api/schema";
import { call } from "./api/client";
import { serverApi } from "./api/server";

export type ProductPage = components["schemas"]["ProductPage"];

/** One page of products, or null if the API is down, slow or answered an error. */
export async function loadCatalogue(
  query: CatalogueQuery,
): Promise<ProductPage | null> {
  // API calls follow: make them for each visit, never at build time.
  await io();
  return call(
    serverApi().GET("/v1/products", {
      params: {
        query: {
          q: query.q || undefined,
          category: query.category || undefined,
          page: query.page,
          page_size: PAGE_SIZE,
        },
      },
    }),
  ).catch(() => null);
}
