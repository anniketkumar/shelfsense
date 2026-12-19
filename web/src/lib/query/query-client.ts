// TanStack Query keeps API answers in a cache in the browser, so pages
// don't fetch the same data twice and can show loading/error states.
import { isServer, QueryClient } from "@tanstack/react-query";
import { ApiError } from "@/lib/api/client";

/** How often a failed query is tried again, at most. */
export const MAX_RETRIES = 2;

export function shouldRetry(failureCount: number, error: unknown): boolean {
  // A 4xx means the request itself is wrong (or not allowed); asking again
  // gives the same answer. 429 "too many requests" is the exception.
  if (
    error instanceof ApiError &&
    error.status !== null &&
    error.status >= 400 &&
    error.status < 500 &&
    error.status !== 429
  ) {
    return false;
  }
  return failureCount < MAX_RETRIES;
}

export function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        // Data counts as fresh for 60 s. Without this, data fetched on the
        // server would be fetched again as soon as the page opens.
        staleTime: 60_000,
        retry: shouldRetry,
      },
    },
  });
}

let browserQueryClient: QueryClient | undefined;

/**
 * The server makes a new cache for every request (so customers never see
 * each other's data); the browser keeps one cache for the whole visit.
 */
export function getQueryClient(): QueryClient {
  if (isServer) return makeQueryClient();
  browserQueryClient ??= makeQueryClient();
  return browserQueryClient;
}
