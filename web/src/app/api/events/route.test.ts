import { beforeEach, describe, expect, it, vi } from "vitest";

import { createApiClient } from "@/lib/api/client";

vi.mock("server-only", () => ({}));
const fetchMock = vi.fn<typeof fetch>();
vi.mock("@/lib/api/server", () => ({
  serverApi: () =>
    createApiClient({
      baseUrl: "http://api.test",
      apiKey: "secret",
      fetch: fetchMock,
    }),
}));

const { POST } = await import("./route");

const EVENT = {
  request_id: "00000000-0000-4000-8000-000000000001",
  product_id: "0706016001",
  type: "click",
};

const post = (body: string) =>
  POST(new Request("http://web.test/api/events", { method: "POST", body }));

beforeEach(() => {
  fetchMock.mockReset();
});

describe("POST /api/events", () => {
  it("passes the batch on to /v1/events with the API key", async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 202 }));
    const response = await post(JSON.stringify({ events: [EVENT] }));
    expect(response.status).toBe(202);

    const request = fetchMock.mock.calls[0][0] as Request;
    expect(request.url).toBe("http://api.test/v1/events");
    expect(request.headers.get("X-API-Key")).toBe("secret");
    expect(await request.json()).toEqual({ events: [EVENT] });
  });

  it("passes the API's 422 back", async () => {
    fetchMock.mockResolvedValue(
      Response.json({ detail: "bad id" }, { status: 422 }),
    );
    const response = await post(JSON.stringify({ events: [EVENT] }));
    expect(response.status).toBe(422);
  });

  it("answers 502 when the API can't be reached", async () => {
    fetchMock.mockRejectedValue(new TypeError("fetch failed"));
    const response = await post(JSON.stringify({ events: [EVENT] }));
    expect(response.status).toBe(502);
  });

  it.each([
    ["not JSON", "{oops", 400],
    ["no events", "{}", 422],
    ["an empty list", '{"events": []}', 422],
    ["51 events", JSON.stringify({ events: Array(51).fill(EVENT) }), 422],
    ["a huge body", "x".repeat(70_000), 413],
  ])("refuses %s without calling the API", async (_, body, status) => {
    const response = await post(body);
    expect(response.status).toBe(status);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
