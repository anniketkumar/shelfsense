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

const { PRODUCT_API_TIMEOUT_MS, SIMILAR_COUNT, loadProduct, loadSimilar } =
  await import("./product-data");

const SUMMARY = {
  id: "0706016001",
  name: "Ribbed knit cardigan",
  category: "Garment Upper body",
  price: 34.99,
  image_url: null,
};
const PRODUCT = {
  ...SUMMARY,
  colour: "Black",
  created_at: "2020-06-01T00:00:00Z",
};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const sentUrl = () => new URL((fetchMock.mock.calls[0][0] as Request).url);

beforeEach(() => {
  fetchMock.mockReset();
});

describe("loadProduct", () => {
  it("returns the product", async () => {
    fetchMock.mockResolvedValue(json(200, PRODUCT));
    await expect(loadProduct("0706016001")).resolves.toEqual({
      status: "found",
      product: PRODUCT,
    });
    expect(sentUrl().pathname).toBe("/v1/products/0706016001");
  });

  it.each([404, 422])("treats %i as an unknown product", async (status) => {
    fetchMock.mockResolvedValue(json(status, { detail: "nope" }));
    await expect(loadProduct("nope")).resolves.toEqual({
      status: "not_found",
    });
  });

  it("reports a server error as unavailable, not as unknown", async () => {
    fetchMock.mockResolvedValue(json(500, { detail: "boom" }));
    await expect(loadProduct("0706016001")).resolves.toEqual({
      status: "unavailable",
    });
  });

  it("reports a network failure as unavailable", async () => {
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    await expect(loadProduct("0706016001")).resolves.toEqual({
      status: "unavailable",
    });
  });

  it("gives up after the time limit", async () => {
    vi.useFakeTimers();
    try {
      fetchMock.mockImplementation(
        (input) =>
          new Promise((_, reject) => {
            const signal = (input as Request).signal;
            signal.addEventListener("abort", () => reject(signal.reason));
          }),
      );
      const result = loadProduct("0706016001");
      await vi.advanceTimersByTimeAsync(PRODUCT_API_TIMEOUT_MS + 1);
      await expect(result).resolves.toEqual({ status: "unavailable" });
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("loadSimilar", () => {
  it("asks for 12 similar items and returns them", async () => {
    const items = [{ score: 0.8, product: SUMMARY }];
    fetchMock.mockResolvedValue(json(200, { product_id: "0123456789", items }));
    await expect(loadSimilar("0123456789")).resolves.toEqual(items);
    expect(sentUrl().pathname).toBe("/v1/products/0123456789/similar");
    expect(sentUrl().searchParams.get("k")).toBe(String(SIMILAR_COUNT));
  });

  it("returns an empty list for a product with no similar items", async () => {
    fetchMock.mockResolvedValue(
      json(200, { product_id: "0123456789", items: [] }),
    );
    await expect(loadSimilar("0123456789")).resolves.toEqual([]);
  });

  it("returns null when the API fails", async () => {
    fetchMock.mockResolvedValue(json(503, { detail: "models not loaded" }));
    await expect(loadSimilar("0123456789")).resolves.toBeNull();
  });
});
