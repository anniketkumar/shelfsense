// Turns the API's KPI answer (GET /v1/admin/kpis) into what the admin overview
// page shows: card values and chart rows. No server-only code here, so the chart
// (a browser component) and the tests can use it too.
import type { Schemas } from "./api/client";

export type Kpis = Schemas["Kpis"];
export type Readiness = Schemas["Readiness"];

/** How often the overview asks the server for fresh numbers. */
export const REFRESH_MS = 30_000;

/** The time windows the overview offers (the API also has 30d). */
export const WINDOWS = [
  { value: "1h", label: "1 hour" },
  { value: "24h", label: "24 hours" },
  { value: "7d", label: "7 days" },
] as const;

export type OverviewWindow = (typeof WINDOWS)[number]["value"];

export const DEFAULT_WINDOW: OverviewWindow = "24h";

/** The `?window=` value from the address, or 24 hours if it is missing or unknown. */
export function parseWindow(
  value: string | string[] | undefined,
): OverviewWindow {
  const found = WINDOWS.find((w) => w.value === value);
  return found ? found.value : DEFAULT_WINDOW;
}

/**
 * A readable name for a policy as the API stores it ("linucb:v2" is the ranker
 * with the bandit on top; "fallback:popular" is the best-seller list served when
 * the models can't answer). Anything else is shown as it is.
 */
export function policyLabel(policy: string): string {
  if (policy.startsWith("linucb")) return "Ranker + bandit";
  if (policy === "fallback:popular") return "Popular fallback";
  return policy;
}

/** 0.0338 -> "3.38%". Null (nothing to divide) -> null, which a card shows as a dash. */
export function formatPercent(
  value: number | null | undefined,
  digits = 1,
): string | null {
  if (value === null || value === undefined) return null;
  return `${(value * 100).toFixed(digits)}%`;
}

/** 43.6 -> "44 ms". */
export function formatMs(value: number | null | undefined): string | null {
  if (value === null || value === undefined) return null;
  return `${Math.round(value)} ms`;
}

const COUNT = new Intl.NumberFormat("en-US");

export function formatCount(value: number): string {
  return COUNT.format(value);
}

/** The policies to show, most shown first (so the main one gets the first card and line). */
export function policiesByTraffic(kpis: Kpis): Kpis["ctr_by_policy"] {
  return [...kpis.ctr_by_policy].sort(
    (a, b) => b.impressions - a.impressions || a.policy.localeCompare(b.policy),
  );
}

/** One point in time on the chart: the slot's start and the CTR of each policy. */
export type ChartRow = { start: number } & Record<string, number | null>;

const WINDOW_SECONDS: Record<Kpis["window"], number> = {
  "1h": 3600,
  "24h": 24 * 3600,
  "7d": 7 * 24 * 3600,
  "30d": 30 * 24 * 3600,
};

/**
 * Every time slot of the window, oldest first, with each policy's CTR in it.
 * The API leaves out slots where a policy showed nothing; those become null,
 * so the chart line has a gap there instead of a made-up 0%.
 */
export function chartRows(kpis: Kpis): ChartRow[] {
  const step = kpis.bucket_seconds * 1000;
  const until = Date.parse(kpis.generated_at);
  const first = until - WINDOW_SECONDS[kpis.window] * 1000;
  const policies = kpis.ctr_by_policy.map((p) => p.policy);
  const rows: ChartRow[] = [];
  for (let start = first; start < until; start += step) {
    const row: ChartRow = { start };
    for (const policy of policies) row[policy] = null;
    rows.push(row);
  }
  for (const point of kpis.ctr_series) {
    const index = Math.round((Date.parse(point.start) - first) / step);
    const row = rows[index];
    if (row) row[point.policy] = point.ctr;
  }
  return rows;
}
