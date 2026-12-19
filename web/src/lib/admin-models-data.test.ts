import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "./api/client";

vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ io: async () => {} }));

const fetchMock = vi.fn<typeof fetch>();
vi.mock("./api/server", () => ({
  serverApi: () =>
    createApiClient({ baseUrl: "http://api.test", fetch: fetchMock }),
}));

const { loadModels } = await import("./admin-models-data");

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const READY = {
  ready: true,
  checks: { models: true, redis: true, mysql: true },
  serving_mode: "normal",
};
const MODELS = [
  {
    name: "ranker",
    version: "2",
    alias: "staging",
    promoted_at: "2026-12-13T10:40:00Z",
  },
];

// Answers by address: the two calls run at the same time.
function answer(
  models: () => Promise<Response>,
  ready: () => Promise<Response>,
) {
  fetchMock.mockImplementation(async (input) =>
    (input as Request).url.endsWith("/ready") ? ready() : models(),
  );
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.unstubAllEnvs();
});

describe("loadModels", () => {
  it("returns the models, /ready and the default MLflow address", async () => {
    answer(
      async () => json(200, { models: MODELS }),
      async () => json(200, READY),
    );
    vi.stubEnv("SHELFSENSE_MLFLOW_URL", "");
    expect(await loadModels()).toEqual({
      models: MODELS,
      ready: READY,
      mlflowUrl: "http://localhost:5000",
    });
    const urls = fetchMock.mock.calls.map(([i]) => (i as Request).url).sort();
    expect(urls).toEqual([
      "http://api.test/ready",
      "http://api.test/v1/admin/models",
    ]);
  });

  it("reads the MLflow address from SHELFSENSE_MLFLOW_URL", async () => {
    answer(
      async () => json(200, { models: [] }),
      async () => json(200, READY),
    );
    vi.stubEnv("SHELFSENSE_MLFLOW_URL", "https://mlflow.example");
    expect((await loadModels()).mlflowUrl).toBe("https://mlflow.example");
  });

  it("reads /ready when it answers 503", async () => {
    const down = { ...READY, ready: false, serving_mode: "popularity_only" };
    answer(
      async () => json(200, { models: [] }),
      async () => json(503, down),
    );
    expect((await loadModels()).ready).toEqual(down);
  });

  it("gives null models when the API is down", async () => {
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    const view = await loadModels();
    expect(view.models).toBeNull();
    expect(view.ready).toBeNull();
  });
});
