// A typed client for the ShelfSense API.
//
// Every path, request body and response below is checked by TypeScript
// against schema.d.ts, which is generated from docs/openapi.yaml
// (`npm run api:generate`). If the API's shape changes and schema.d.ts is
// regenerated, any code that no longer fits stops compiling.
//
// This file holds no secrets: keys are passed in by server.ts, so tests can
// build a client with a fake fetch.
import createClient, { type Client, type Middleware } from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type ApiClient = Client<paths>;

/** How long one call may take before it is given up, if not set. */
export const DEFAULT_TIMEOUT_MS = 3000;

/**
 * Why a call failed:
 * - "http": the API answered with an error status (4xx or 5xx).
 * - "timeout": no full answer within the time limit.
 * - "network": the API could not be reached at all.
 */
export type ApiErrorKind = "http" | "timeout" | "network";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  /** HTTP status code; null when there was no answer. */
  readonly status: number | null;
  /** Seconds to wait before trying again, from a 429 or 503 answer. */
  readonly retryAfterSeconds: number | null;

  constructor(
    kind: ApiErrorKind,
    message: string,
    status: number | null = null,
    retryAfterSeconds: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface ApiClientOptions {
  /** Where the API runs, e.g. http://localhost:8000. */
  baseUrl: string;
  /** Sent as X-API-Key on every route except /v1/admin/*. */
  apiKey?: string;
  /** Sent as X-Admin-Key on /v1/admin/* routes only. */
  adminKey?: string;
  timeoutMs?: number;
  /** Replaced in tests; the real fetch otherwise. */
  fetch?: typeof globalThis.fetch;
}

/** Builds a client. Use `call()` around each request to get data or an ApiError. */
export function createApiClient(options: ApiClientOptions): ApiClient {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const baseFetch = options.fetch ?? globalThis.fetch;

  // Each request gets its own timer. AbortSignal.any keeps a caller's own
  // cancel signal working too.
  const fetchWithTimeout = (request: Request): Promise<Response> => {
    const signal = AbortSignal.any([
      request.signal,
      AbortSignal.timeout(timeoutMs),
    ]);
    return baseFetch(new Request(request, { signal }));
  };

  const client = createClient<paths>({
    baseUrl: options.baseUrl.replace(/\/+$/, ""),
    fetch: fetchWithTimeout,
  });
  client.use(authHeaders(options.apiKey, options.adminKey));
  return client;
}

function authHeaders(apiKey?: string, adminKey?: string): Middleware {
  return {
    onRequest({ request, schemaPath }) {
      if (schemaPath.startsWith("/v1/admin/")) {
        if (adminKey) request.headers.set("X-Admin-Key", adminKey);
      } else if (apiKey) {
        request.headers.set("X-API-Key", apiKey);
      }
      return request;
    },
  };
}

type FetchResult<T> = { data?: T; error?: unknown; response: Response };

/**
 * Waits for one request and returns its data, or throws an ApiError.
 *
 *   const page = await call(api.GET("/v1/products", { params: { query: { page: 1 } } }));
 */
export async function call<T>(request: Promise<FetchResult<T>>): Promise<T> {
  let result: FetchResult<T>;
  try {
    result = await request;
  } catch (err) {
    throw toApiError(err);
  }
  const { response } = result;
  if (!response.ok) {
    throw new ApiError(
      "http",
      errorMessage(result.error, response),
      response.status,
      retryAfter(response),
    );
  }
  return result.data as T;
}

function toApiError(err: unknown): unknown {
  if (err instanceof ApiError) return err;
  // Checked by name: DOMException is not always the same class (e.g. in tests).
  const name = (err as { name?: unknown } | null)?.name;
  if (name === "TimeoutError") {
    return new ApiError("timeout", "The API took too long to answer.");
  }
  // The caller cancelled on purpose (e.g. the page was left): pass it on as is.
  if (name === "AbortError") return err;
  return new ApiError("network", "The API could not be reached.");
}

/** FastAPI sends {"detail": "text"}, or a list of problems for a 422. */
function errorMessage(error: unknown, response: Response): string {
  if (error && typeof error === "object" && "detail" in error) {
    const { detail } = error as { detail: unknown };
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d: { loc?: unknown[]; msg?: string }) =>
          [d.loc?.join("."), d.msg].filter(Boolean).join(": "),
        )
        .join("; ");
    }
  }
  return `The API answered ${response.status} ${response.statusText}`.trim();
}

function retryAfter(response: Response): number | null {
  const value = Number(response.headers.get("Retry-After"));
  return Number.isFinite(value) && value > 0 ? value : null;
}
