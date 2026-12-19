import { describe, expect, it } from "vitest";
import { ApiError } from "@/lib/api/client";
import { MAX_RETRIES, makeQueryClient, shouldRetry } from "./query-client";

describe("shouldRetry", () => {
  it.each([400, 401, 404, 422])("does not retry a %i", (status) => {
    expect(shouldRetry(0, new ApiError("http", "no", status))).toBe(false);
  });

  it.each([
    ["a 429", new ApiError("http", "slow down", 429)],
    ["a 503", new ApiError("http", "not ready", 503)],
    ["a timeout", new ApiError("timeout", "slow")],
    ["a network error", new ApiError("network", "down")],
  ])("retries %s, at most MAX_RETRIES times", (_, error) => {
    expect(shouldRetry(0, error)).toBe(true);
    expect(shouldRetry(MAX_RETRIES, error)).toBe(false);
  });
});

describe("makeQueryClient", () => {
  it("uses the retry rule and a 60 s fresh time", () => {
    const options = makeQueryClient().getDefaultOptions().queries;
    expect(options?.retry).toBe(shouldRetry);
    expect(options?.staleTime).toBe(60_000);
  });
});
