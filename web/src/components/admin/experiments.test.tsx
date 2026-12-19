import { render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ExperimentArm } from "@/lib/admin-experiments";

const load = vi.fn<() => Promise<ExperimentArm[] | null>>();
vi.mock("@/lib/admin-experiments-data", () => ({ loadExperiments: load }));

const { Experiments } = await import("./experiments");

const est = (value: number, half: number) => ({
  value,
  ci_low: value - half,
  ci_high: value + half,
  confidence_level: 0.95,
});
const results = (ctr: number, half: number) => ({
  simulated: true,
  impressions: 1000,
  ctr: est(ctr, half),
  ope: [
    { estimator: "IPS" as const, ...est(ctr, half) },
    { estimator: "DR" as const, ...est(ctr, half) },
  ],
});
const arm = (
  id: number,
  name: string,
  armName: string,
  r: ExperimentArm["results"],
): ExperimentArm => ({
  id,
  name,
  arm: armName,
  policy_version: `${armName}:v${id}`,
  started_at: "2026-12-19T04:00:00Z",
  ended_at: r ? "2026-12-19T05:00:00Z" : null,
  results: r,
});

async function show() {
  render(await Experiments());
}

beforeEach(() => {
  load.mockReset();
});

describe("Experiments", () => {
  it("shows every row, grouped into experiments", async () => {
    load.mockResolvedValue([
      arm(1, "flat", "control", results(0.1, 0.002)),
      arm(2, "flat", "treatment", results(0.1001, 0.002)),
      arm(3, "live", "control", null),
      arm(4, "live", "treatment", null),
      arm(5, "live", "extra", null),
    ]);
    await show();
    expect(screen.getByText("2 experiments")).toBeInTheDocument();
    const tables = screen.getAllByRole("table");
    const bodyRows = tables.flatMap((t) =>
      within(t).getAllByRole("row").slice(1),
    );
    expect(bodyRows).toHaveLength(5);
    expect(screen.getByText("Running")).toBeInTheDocument();
    expect(screen.getByText(/have not been saved yet/)).toBeInTheDocument();
  });

  it("calls an interval through zero inconclusive", async () => {
    load.mockResolvedValue([
      arm(1, "flat", "control", results(0.1, 0.002)),
      arm(2, "flat", "treatment", results(0.1001, 0.002)),
    ]);
    await show();
    expect(screen.getAllByText("Inconclusive")).toHaveLength(2);
    expect(
      screen.getByText(/No clear difference\. treatment:v2 was 0\.10% higher/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Both estimators agree: no clear difference/),
    ).toBeInTheDocument();
  });

  it("calls a clear win better", async () => {
    load.mockResolvedValue([
      arm(1, "win", "control", results(0.1, 0.001)),
      arm(2, "win", "treatment", results(0.12, 0.001)),
    ]);
    await show();
    expect(screen.getAllByText("Better")).toHaveLength(2);
    expect(screen.getByText(/treatment:v2 did better/)).toBeInTheDocument();
  });

  it("says when the API is down or there is nothing yet", async () => {
    load.mockResolvedValue(null);
    await show();
    expect(screen.getByText(/can't be loaded right now/)).toBeInTheDocument();
    load.mockResolvedValue([]);
    await show();
    expect(screen.getByText(/No experiments yet/)).toBeInTheDocument();
  });
});
