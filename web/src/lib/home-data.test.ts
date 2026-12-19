import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "./api/client";

vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ io: async () => {} }));
// React's cache() only works inside a server render; here it just calls through.
vi.mock("react", async (original) => ({
  ...(await original<typeof import("react")>()),
  cache: <T>(fn: T) => fn,
}));

const fetchMock = vi.fn<typeof fetch>();
vi.mock("./api/server", () => ({
  serverApi: () =>
    createApiClient({ baseUrl: "http://api.test", fetch: fetchMock }),
}));

const {
  HOME_API_TIMEOUT_MS,
  loadRecommendations,
  loadTrending,
  resetTrendingMemory,
} = await import("./home-data");

const PRODUCT = {
  id: "0706016001",
  name: "Relaxed cotton tee",
  category: "Garment Upper body",
  price: 12.99,
  image_url: null,
};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

async function sentBody(): Promise<Record<string, unknown>> {
  const request = fetchMock.mock.calls[0][0] as Request;
  return (await request.json()) as Record<string, unknown>;
}

beforeEach(() => {
  fetchMock.mockReset();
  resetTrendingMemory();
});

describe("loadRecommendations", () => {
  it("asks for 12 items for the chosen customer", async () => {
    const item = {
      product_id: PRODUCT.id,
      rank: 1,
      score: 0.9,
      propensity: 1,
      is_exploration: false,
      product: PRODUCT,
    };
    fetchMock.mockResolvedValue(
      json(200, {
        request_id: "00000000-0000-4000-8000-000000000000",
        policy: "linucb",
        model_versions: { retriever: null, ranker: null, bandit_policy: null },
        items: [item],
      }),
    );

    expect(await loadRecommendations("demo-0001")).toEqual({
      requestId: "00000000-0000-4000-8000-000000000000",
      items: [item],
    });
    const body = await sentBody();
    expect(body.customer_id).toBe("demo-0001");
    expect(body.k).toBe(12);
  });

  it("sends no customer_id for a new visitor", async () => {
    fetchMock.mockResolvedValue(json(500, { detail: "boom" }));
    await loadRecommendations(null);
    expect(await sentBody()).not.toHaveProperty("customer_id");
  });

  it("gives null when the API fails", async () => {
    fetchMock.mockResolvedValue(json(500, { detail: "boom" }));
    expect(await loadRecommendations("demo-0001")).toBeNull();
  });

  it("gives up after the home page time limit", async () => {
    vi.useFakeTimers();
    try {
      // An API that never answers, until the request is cancelled.
      fetchMock.mockImplementation(
        (input) =>
          new Promise((_, reject) => {
            const { signal } = input as Request;
            signal.addEventListener("abort", () => reject(signal.reason));
          }),
      );
      const pending = loadRecommendations("demo-0001");
      await vi.advanceTimersByTimeAsync(HOME_API_TIMEOUT_MS + 10);
      expect(await pending).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("loadTrending", () => {
  const items = [{ units: 900, product: PRODUCT }];

  it("asks for 12 best sellers", async () => {
    fetchMock.mockResolvedValue(json(200, { items }));
    expect(await loadTrending()).toEqual(items);
    const request = fetchMock.mock.calls[0][0] as Request;
    expect(request.url).toBe("http://api.test/v1/products/trending?k=12");
  });

  it("gives null when the API fails and nothing loaded before", async () => {
    fetchMock.mockResolvedValue(json(503, { detail: "not ready" }));
    expect(await loadTrending()).toBeNull();
  });

  it("falls back to the last list that loaded", async () => {
    fetchMock.mockResolvedValueOnce(json(200, { items }));
    await loadTrending();
    fetchMock.mockRejectedValueOnce(new TypeError("fetch failed"));
    expect(await loadTrending()).toEqual(items);
  });
});
