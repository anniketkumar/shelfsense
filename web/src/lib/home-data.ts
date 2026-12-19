// What the home page asks the API for. Both rows share one time limit, so the
// page always shows real items or a fallback within the 1.5 s budget (issue #53).
import "server-only";
import { io } from "next/cache";
import { cache } from "react";

import { call, type Schemas } from "./api/client";
import { serverApi } from "./api/server";

/**
 * Longest wait for one API call on the home page. The API's p95 is about 44 ms
 * under load, so this only matters when the API is down or stuck; it leaves
 * time to render inside the 1.5 s budget.
 */
export const HOME_API_TIMEOUT_MS = 1200;

/** How many items each row shows. */
export const ROW_SIZE = 12;

export type RecommendedItem = Schemas["RecommendedItem"];
export type TrendingItem = Schemas["TrendingItem"];

/** One served list: its id (sent back with every click on it) and its items. */
export type Recommendations = { requestId: string; items: RecommendedItem[] };

/**
 * "Recommended for you" from POST /v1/recommend, or null if the API failed or
 * was too slow. No customer id means a new visitor (cold-start picks).
 * `requestId` names this list, so clicks on it can be matched to it (#55).
 */
export async function loadRecommendations(
  customerId: string | null,
): Promise<Recommendations | null> {
  // An API call follows: make it for each visit, never at build time.
  await io();
  try {
    const result = await call(
      serverApi().POST("/v1/recommend", {
        body: {
          ...(customerId ? { customer_id: customerId } : {}),
          k: ROW_SIZE,
          context: { ts: new Date().toISOString(), channel: "web" },
        },
        signal: AbortSignal.timeout(HOME_API_TIMEOUT_MS),
      }),
    );
    return { requestId: result.request_id, items: result.items };
  } catch {
    return null;
  }
}

// The last trending list that loaded, kept in this server's memory. If the API
// goes down, the home page can still show it instead of an empty row.
let lastTrending: TrendingItem[] | null = null;

async function fetchTrending(): Promise<TrendingItem[] | null> {
  await io();
  try {
    const result = await call(
      serverApi().GET("/v1/products/trending", {
        params: { query: { k: ROW_SIZE } },
        signal: AbortSignal.timeout(HOME_API_TIMEOUT_MS),
      }),
    );
    if (result.items.length > 0) lastTrending = result.items;
    return result.items;
  } catch {
    return lastTrending;
  }
}

/**
 * The store's best sellers from GET /v1/products/trending. If the API fails,
 * the last list that loaded; null if none ever did. `cache` makes the two
 * rows that need it share one API call per page view.
 */
export const loadTrending = cache(fetchTrending);

/** Only for tests: forget the remembered trending list. */
export function resetTrendingMemory(): void {
  lastTrending = null;
}
