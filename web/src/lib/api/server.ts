// The API client the Next.js server uses. "server-only" makes the build fail
// if a browser component imports this file, so the keys never reach a browser
// (ADR-009).
import "server-only";
import { createApiClient, DEFAULT_TIMEOUT_MS, type ApiClient } from "./client";

let cached: ApiClient | undefined;

/**
 * One shared client, set up from environment variables:
 * - SHELFSENSE_API_URL (default http://localhost:8000)
 * - SHELFSENSE_API_KEY, SHELFSENSE_ADMIN_KEY (same values the API is given)
 * - SHELFSENSE_API_TIMEOUT_MS (default 3000)
 */
export function serverApi(): ApiClient {
  cached ??= createApiClient({
    baseUrl: process.env.SHELFSENSE_API_URL ?? "http://localhost:8000",
    apiKey: process.env.SHELFSENSE_API_KEY,
    adminKey: process.env.SHELFSENSE_ADMIN_KEY,
    timeoutMs:
      Number(process.env.SHELFSENSE_API_TIMEOUT_MS) || DEFAULT_TIMEOUT_MS,
  });
  return cached;
}
