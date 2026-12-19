// What the product page asks the API for: the product itself and its
// "Similar items" (issue #54).
import "server-only";
import { io } from "next/cache";
import { cache } from "react";

import { ApiError, call, type Schemas } from "./api/client";
import { serverApi } from "./api/server";

/**
 * Longest wait for one API call on the product page. Same as the home page:
 * the API answers in tens of milliseconds, so this only matters when it is
 * down or stuck.
 */
export const PRODUCT_API_TIMEOUT_MS = 1200;

/** How many similar items the row shows. */
export const SIMILAR_COUNT = 12;

export type Product = Schemas["Product"];
export type SimilarItem = Schemas["SimilarItem"];

/** The answer for one product id. */
export type ProductResult =
  | { status: "found"; product: Product }
  /** The API says no such product (404), or the id can't be one (422). */
  | { status: "not_found" }
  /** The API failed or was too slow: we can't tell if the product exists. */
  | { status: "unavailable" };

async function fetchProduct(id: string): Promise<ProductResult> {
  // An API call follows: make it for each visit, never at build time.
  await io();
  try {
    const product = await call(
      serverApi().GET("/v1/products/{id}", {
        params: { path: { id } },
        signal: AbortSignal.timeout(PRODUCT_API_TIMEOUT_MS),
      }),
    );
    return { status: "found", product };
  } catch (err) {
    if (err instanceof ApiError && (err.status === 404 || err.status === 422)) {
      return { status: "not_found" };
    }
    return { status: "unavailable" };
  }
}

/**
 * One product from GET /v1/products/{id}. `cache` lets the page title and the
 * page body share one API call per page view.
 */
export const loadProduct = cache(fetchProduct);

/**
 * "Similar items" from GET /v1/products/{id}/similar, most similar first.
 * An empty list means the product has no vector yet (it never sold before the
 * index was built); null means the API failed or was too slow.
 */
export async function loadSimilar(id: string): Promise<SimilarItem[] | null> {
  await io();
  try {
    const result = await call(
      serverApi().GET("/v1/products/{id}/similar", {
        params: { path: { id }, query: { k: SIMILAR_COUNT } },
        signal: AbortSignal.timeout(PRODUCT_API_TIMEOUT_MS),
      }),
    );
    return result.items;
  } catch {
    return null;
  }
}
