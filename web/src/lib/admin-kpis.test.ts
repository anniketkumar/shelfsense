import { describe, expect, it } from "vitest";

import {
  chartRows,
  formatMs,
  formatPercent,
  parseWindow,
  policiesByTraffic,
  policyLabel,
  type Kpis,
} from "./admin-kpis";

const KPIS: Kpis = {
  window: "1h",
  generated_at: "2026-12-19T10:00:00Z",
  ctr_by_policy: [
    { policy: "fallback:popular", impressions: 10, clicks: 1, ctr: 0.1 },
    { policy: "linucb:v2", impressions: 300, clicks: 9, ctr: 0.03 },
  ],
  exploration_share: 0.1,
  coverage: 0.2,
  latency_p95_ms: 43.6,
  bucket_seconds: 300,
  ctr_series: [
    // First slot (09:00) and the last one (09:55); nothing in between.
    {
      start: "2026-12-19T09:00:00Z",
      policy: "linucb:v2",
      impressions: 100,
      clicks: 3,
      ctr: 0.03,
    },
    {
      start: "2026-12-19T09:55:00Z",
      policy: "linucb:v2",
      impressions: 200,
      clicks: 6,
      ctr: 0.03,
    },
    {
      start: "2026-12-19T09:55:00Z",
      policy: "fallback:popular",
      impressions: 10,
      clicks: 1,
      ctr: 0.1,
    },
  ],
};

describe("parseWindow", () => {
  it("accepts the three windows and falls back to 24 hours", () => {
    expect(parseWindow("1h")).toBe("1h");
    expect(parseWindow("7d")).toBe("7d");
    expect(parseWindow(undefined)).toBe("24h");
    expect(parseWindow("30d")).toBe("24h");
    expect(parseWindow(["1h", "7d"])).toBe("24h");
  });
});

describe("formatting", () => {
  it("shows percentages, milliseconds and dashes", () => {
    expect(formatPercent(0.03381, 2)).toBe("3.38%");
    expect(formatPercent(0.0962)).toBe("9.6%");
    expect(formatPercent(null)).toBeNull();
    expect(formatMs(43.6)).toBe("44 ms");
    expect(formatMs(null)).toBeNull();
  });

  it("names the policies", () => {
    expect(policyLabel("linucb:v2")).toBe("Ranker + bandit");
    expect(policyLabel("fallback:popular")).toBe("Popular fallback");
    expect(policyLabel("something:v9")).toBe("something:v9");
  });

  it("puts the policy with the most traffic first", () => {
    expect(policiesByTraffic(KPIS).map((p) => p.policy)).toEqual([
      "linucb:v2",
      "fallback:popular",
    ]);
  });
});

describe("chartRows", () => {
  it("has one row per slot and leaves gaps where a policy showed nothing", () => {
    const rows = chartRows(KPIS);
    expect(rows).toHaveLength(12);
    expect(new Date(rows[0]!.start).toISOString()).toBe(
      "2026-12-19T09:00:00.000Z",
    );
    expect(rows[0]).toMatchObject({
      "linucb:v2": 0.03,
      "fallback:popular": null,
    });
    expect(rows[5]).toMatchObject({
      "linucb:v2": null,
      "fallback:popular": null,
    });
    expect(rows[11]).toMatchObject({
      "linucb:v2": 0.03,
      "fallback:popular": 0.1,
    });
  });

  it("is empty-lined with no traffic", () => {
    const rows = chartRows({ ...KPIS, ctr_by_policy: [], ctr_series: [] });
    expect(rows).toHaveLength(12);
    expect(Object.keys(rows[0]!)).toEqual(["start"]);
  });
});
