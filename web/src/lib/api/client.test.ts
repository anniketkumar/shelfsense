import { describe, expect, it, vi } from "vitest";
import { ApiError, call, createApiClient } from "./client";

const BASE = "http://api.test";

function json(body: unknown, status = 200, headers: HeadersInit = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/** A fake fetch that records each request and answers with `answer`. */
function fakeFetch(answer: (request: Request) => Promise<Response> | Response) {
  const requests: Request[] = [];
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const request = input as Request;
    requests.push(request);
    return answer(request);
  });
  return { fetch: fetch as unknown as typeof globalThis.fetch, requests };
}

describe("createApiClient", () => {
  it("returns typed data and sends X-API-Key on store routes", async () => {
    const product = { id: "0108775015", name: "Strap top", price: 9.99 };
    const { fetch, requests } = fakeFetch(() => json(product));
    const api = createApiClient({
      baseUrl: `${BASE}/`,
      apiKey: "store-key",
      adminKey: "admin-key",
      fetch,
    });

    const data = await call(
      api.GET("/v1/products/{id}", { params: { path: { id: "0108775015" } } }),
    );

    expect(data.name).toBe("Strap top");
    expect(requests[0].url).toBe(`${BASE}/v1/products/0108775015`);
    expect(requests[0].headers.get("X-API-Key")).toBe("store-key");
    expect(requests[0].headers.get("X-Admin-Key")).toBeNull();
  });

  it("sends only X-Admin-Key on admin routes", async () => {
    const { fetch, requests } = fakeFetch(() => json({ models: [] }));
    const api = createApiClient({
      baseUrl: BASE,
      apiKey: "store-key",
      adminKey: "admin-key",
      fetch,
    });

    await call(api.GET("/v1/admin/models"));

    expect(requests[0].headers.get("X-Admin-Key")).toBe("admin-key");
    expect(requests[0].headers.get("X-API-Key")).toBeNull();
  });

  it("sends a JSON body and query parameters", async () => {
    const { fetch, requests } = fakeFetch(() =>
      json({ items: [], page: 2, page_size: 24, total: 0 }),
    );
    const api = createApiClient({ baseUrl: BASE, fetch });

    await call(
      api.GET("/v1/products", {
        params: { query: { category: "Dresses", page: 2 } },
      }),
    );
    await call(
      api.POST("/v1/feedback", {
        body: {
          request_id: "6f1c2b9e-0000-4000-8000-000000000000",
          product_id: "0108775015",
          reward: 1,
        },
      }),
    ).catch(() => undefined);

    expect(new URL(requests[0].url).search).toBe("?category=Dresses&page=2");
    expect(requests[1].method).toBe("POST");
    expect(await requests[1].json()).toMatchObject({ reward: 1 });
  });

  it("turns an error answer into ApiError with FastAPI's detail", async () => {
    const { fetch } = fakeFetch(() =>
      json({ detail: "Too many requests" }, 429, { "Retry-After": "3" }),
    );
    const api = createApiClient({ baseUrl: BASE, fetch });

    const err = await call(api.GET("/v1/customers/demo")).catch((e) => e);

    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({
      kind: "http",
      status: 429,
      message: "Too many requests",
      retryAfterSeconds: 3,
    });
  });

  it("joins a 422's list of problems into one message", async () => {
    const detail = [{ loc: ["query", "page"], msg: "must be >= 1", type: "x" }];
    const { fetch } = fakeFetch(() => json({ detail }, 422));
    const api = createApiClient({ baseUrl: BASE, fetch });

    const err = await call(api.GET("/v1/products")).catch((e) => e);

    expect(err).toMatchObject({
      status: 422,
      message: "query.page: must be >= 1",
    });
  });

  it("gives up after the time limit with a timeout error", async () => {
    // Never answers; only rejects when the request's signal aborts.
    const { fetch } = fakeFetch(
      (request) =>
        new Promise((_, reject) =>
          request.signal.addEventListener("abort", () =>
            reject(request.signal.reason),
          ),
        ),
    );
    const api = createApiClient({ baseUrl: BASE, timeoutMs: 20, fetch });

    const err = await call(api.GET("/health")).catch((e) => e);

    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ kind: "timeout", status: null });
  });

  it("reports an unreachable API as a network error", async () => {
    const { fetch } = fakeFetch(() => {
      throw new TypeError("fetch failed");
    });
    const api = createApiClient({ baseUrl: BASE, fetch });

    const err = await call(api.GET("/health")).catch((e) => e);

    expect(err).toMatchObject({ kind: "network", status: null });
  });

  it("rejects paths and bodies that are not in openapi.yaml (type check)", () => {
    const api = createApiClient({ baseUrl: BASE, fetch: vi.fn() });
    // These lines only need to compile. `npm run typecheck` fails if the
    // marked lines ever stop being type errors.
    const typoInPath = () =>
      // @ts-expect-error -- "/v1/product" is not an API route
      api.GET("/v1/product");
    const wrongBody = () =>
      api.POST("/v1/feedback", {
        // @ts-expect-error -- reward must be a number
        body: { request_id: "x", product_id: "y", reward: "1" },
      });
    expect(typoInPath).toBeTypeOf("function");
    expect(wrongBody).toBeTypeOf("function");
  });
});
