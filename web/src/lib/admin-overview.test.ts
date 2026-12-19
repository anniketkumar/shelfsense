import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "./api/client";

vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ io: async () => {} }));

const fetchMock = vi.fn<typeof fetch>();
vi.mock("./api/server", () => ({
  serverApi: () =>
    createApiClient({ baseUrl: "http://api.test", fetch: fetchMock }),
}));

const { loadOverview } = await import("./admin-overview");

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const READY = {
  ready: false,
  checks: { models: false, redis: true, mysql: true },
  serving_mode: "normal",
};

function answer(kpis: Response, ready: Response) {
  fetchMock.mockImplementation(async (input) => {
    const url = new URL((input as Request).url);
    return url.pathname === "/ready" ? ready.clone() : kpis.clone();
  });
}

beforeEach(() => {
  fetchMock.mockReset();
});

describe("loadOverview", () => {
  it("asks for the chosen window and returns both answers", async () => {
    const kpis = { window: "1h", ctr_by_policy: [] };
    answer(json(200, kpis), json(200, { ...READY, ready: true }));
    const result = await loadOverview("1h");
    expect(result.kpis).toEqual(kpis);
    expect(result.ready?.ready).toBe(true);
    const urls = fetchMock.mock.calls.map(([input]) =>
      typeof input === "object" && "url" in input ? input.url : String(input),
    );
    expect(urls).toContain("http://api.test/v1/admin/kpis?window=1h");
  });

  it("gives null KPIs on a 503 and still reads /ready's 503 body", async () => {
    answer(json(503, { detail: "still counting" }), json(503, READY));
    const result = await loadOverview("24h");
    expect(result.kpis).toBeNull();
    expect(result.ready).toEqual(READY);
  });

  it("gives nulls when the API is down", async () => {
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    expect(await loadOverview("24h")).toEqual({ kpis: null, ready: null });
  });
});
