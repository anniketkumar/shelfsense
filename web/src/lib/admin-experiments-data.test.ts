import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "./api/client";

vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ io: async () => {} }));

const fetchMock = vi.fn<typeof fetch>();
vi.mock("./api/server", () => ({
  serverApi: () =>
    createApiClient({ baseUrl: "http://api.test", fetch: fetchMock }),
}));

const { loadExperiments } = await import("./admin-experiments-data");

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

beforeEach(() => {
  fetchMock.mockReset();
});

describe("loadExperiments", () => {
  it("returns every row the API sends", async () => {
    const rows = [{ id: 1 }, { id: 2 }];
    fetchMock.mockResolvedValue(json(200, { experiments: rows }));
    expect(await loadExperiments()).toEqual(rows);
    const [input] = fetchMock.mock.calls[0];
    expect((input as Request).url).toBe("http://api.test/v1/admin/experiments");
  });

  it("gives null on a 503", async () => {
    fetchMock.mockResolvedValue(json(503, { detail: "down" }));
    expect(await loadExperiments()).toBeNull();
  });

  it("gives null when the API is down", async () => {
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    expect(await loadExperiments()).toBeNull();
  });
});
