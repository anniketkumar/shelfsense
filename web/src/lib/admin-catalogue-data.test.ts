import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "./api/client";

vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ io: async () => {} }));

const fetchMock = vi.fn<typeof fetch>();
vi.mock("./api/server", () => ({
  serverApi: () =>
    createApiClient({ baseUrl: "http://api.test", fetch: fetchMock }),
}));

const { loadCatalogue } = await import("./admin-catalogue-data");

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const requestedUrl = () => {
  const [input] = fetchMock.mock.calls[0];
  return new URL((input as Request).url);
};

beforeEach(() => {
  fetchMock.mockReset();
});

describe("loadCatalogue", () => {
  it("asks the API for one page of 10 with the filters", async () => {
    const page = { items: [], page: 3, page_size: 10, total: 25 };
    fetchMock.mockResolvedValue(json(200, page));
    const result = await loadCatalogue({
      q: "knit",
      category: "Shoes",
      page: 3,
    });
    expect(result).toEqual(page);
    const url = requestedUrl();
    expect(url.pathname).toBe("/v1/products");
    expect(Object.fromEntries(url.searchParams)).toEqual({
      q: "knit",
      category: "Shoes",
      page: "3",
      page_size: "10",
    });
  });

  it("leaves empty filters out of the request", async () => {
    fetchMock.mockResolvedValue(
      json(200, { items: [], page: 1, page_size: 10, total: 0 }),
    );
    await loadCatalogue({ q: "", category: "", page: 1 });
    expect(Object.fromEntries(requestedUrl().searchParams)).toEqual({
      page: "1",
      page_size: "10",
    });
  });

  it("returns null when the API answers an error or can't be reached", async () => {
    fetchMock.mockResolvedValue(json(503, { detail: "MySQL is down" }));
    expect(await loadCatalogue({ q: "", category: "", page: 1 })).toBeNull();
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    expect(await loadCatalogue({ q: "", category: "", page: 1 })).toBeNull();
  });
});
