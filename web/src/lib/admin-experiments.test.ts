import { describe, expect, it } from "vitest";

import {
  abRows,
  abVerdictText,
  axisFor,
  compare,
  formatChange,
  formatInterval,
  formatTick,
  groupExperiments,
  opeRows,
  opeVerdict,
  verdictOf,
  type ChartRow,
  type Comparison,
  type Estimate,
  type ExperimentArm,
} from "./admin-experiments";

const est = (value: number, ci_low: number, ci_high: number): Estimate => ({
  value,
  ci_low,
  ci_high,
  confidence_level: 0.95,
});

function arm(
  id: number,
  name: string,
  armName: string,
  ctr: Estimate | null,
  ope: Estimate[] = [],
  ended = true,
): ExperimentArm {
  return {
    id,
    name,
    arm: armName,
    policy_version: `${armName}:v1`,
    started_at: `2026-12-1${id}T00:00:00Z`,
    ended_at: ended ? "2026-12-19T00:00:00Z" : null,
    results: ctr && {
      simulated: true,
      impressions: 1000,
      ctr,
      ope: (["IPS", "SNIPS", "DM", "DR"] as const)
        .slice(0, ope.length)
        .map((estimator, i) => ({ estimator, ...ope[i] })),
    },
  };
}

const row = (label: string, low: number, high: number): ChartRow => ({
  label,
  comparison: { change: (low + high) / 2, low, high, level: 0.95 },
});

describe("groupExperiments", () => {
  it("groups rows by name, control first, keeping the API's order", () => {
    const rows = [
      arm(4, "b", "treatment", null, [], false),
      arm(3, "b", "control", null, [], false),
      arm(1, "a", "treatment", est(0.1, 0.09, 0.11)),
      arm(2, "a", "control", est(0.1, 0.09, 0.11)),
    ];
    const [b, a] = groupExperiments(rows);
    expect(b.name).toBe("b");
    expect(b.running).toBe(true);
    expect(b.hasResults).toBe(false);
    expect(a.arms.map((x) => x.arm)).toEqual(["control", "treatment"]);
    expect(a.running).toBe(false);
    expect(a.hasResults).toBe(true);
    expect(a.simulated).toBe(true);
    expect(a.startedAt).toBe("2026-12-11T00:00:00Z");
  });

  it("uses the lowest id as the baseline when no arm is called control", () => {
    const [e] = groupExperiments([
      arm(7, "x", "beta", null),
      arm(5, "x", "alpha", null),
    ]);
    expect(e.control.arm).toBe("alpha");
    expect(e.others.map((x) => x.arm)).toEqual(["beta"]);
  });
});

describe("compare", () => {
  it("adds the two half-widths like independent errors", () => {
    // half-widths 0.003 and 0.004 -> 0.005; difference -0.01 on 0.1.
    const c = compare(est(0.1, 0.097, 0.103), est(0.09, 0.086, 0.094))!;
    expect(c.change).toBeCloseTo(-0.1);
    expect(c.low).toBeCloseTo(-0.15);
    expect(c.high).toBeCloseTo(-0.05);
    expect(verdictOf(c)).toBe("worse");
  });

  it("refuses a zero control or mixed confidence levels", () => {
    expect(compare(est(0, 0, 0), est(0.1, 0.09, 0.11))).toBeNull();
    expect(
      compare(est(0.1, 0.09, 0.11), {
        ...est(0.1, 0.09, 0.11),
        confidence_level: 0.9,
      }),
    ).toBeNull();
  });

  it("matches the saved simulated A/B test: -0.66%, not significant", () => {
    const c = compare(
      est(0.02887191084226742, 0.02853178826395812, 0.02921203342057671),
      est(0.028679958064592857, 0.028337659216677413, 0.0290222569125083),
    )!;
    expect(formatChange(c.change)).toBe("-0.66%");
    expect(verdictOf(c)).toBe("inconclusive");
  });
});

describe("verdicts", () => {
  it("is better or worse only when the interval leaves zero", () => {
    const c = (low: number, high: number): Comparison => ({
      change: 0,
      low,
      high,
      level: 0.95,
    });
    expect(verdictOf(c(0.01, 0.02))).toBe("better");
    expect(verdictOf(c(-0.02, -0.01))).toBe("worse");
    expect(verdictOf(c(-0.01, 0.02))).toBe("inconclusive");
    expect(verdictOf(c(0, 0.02))).toBe("inconclusive");
  });

  it("writes an A/B sentence for each outcome", () => {
    expect(abVerdictText(row("linucb:v2", -0.031, 0.018))).toBe(
      "No clear difference. linucb:v2 was 0.65% lower, but the interval includes zero, so this could be chance.",
    );
    expect(abVerdictText(row("linucb:v1", 0.05, 0.11))).toMatch(
      /^linucb:v1 did better: .* 8\.00% higher/,
    );
    expect(abVerdictText(row("x", -0.11, -0.05))).toMatch(/^x did worse/);
  });

  it("sums up several estimators", () => {
    const flat = ["IPS", "SNIPS", "Direct method", "Doubly robust"];
    expect(opeVerdict(flat.map((l) => row(l, -0.05, 0.02)))).toEqual({
      verdict: "inconclusive",
      text: "All four estimators agree: no clear difference from the control.",
    });
    expect(opeVerdict(flat.map((l) => row(l, 0.01, 0.02))).verdict).toBe(
      "better",
    );
    expect(
      opeVerdict([
        row("IPS", -0.05, 0.02),
        row("SNIPS", -0.05, 0.02),
        row("Direct method", -0.05, -0.03),
        row("Doubly robust", 0.01, 0.02),
      ]),
    ).toEqual({
      verdict: "inconclusive",
      text: "The estimators disagree: Doubly robust says better; Direct method says worse; IPS and SNIPS see no clear difference.",
    });
  });
});

describe("chart rows", () => {
  const ope = [est(0.1, 0.09, 0.11), est(0.1, 0.09, 0.11)];
  const [e] = groupExperiments([
    arm(1, "a", "control", est(0.1, 0.099, 0.101), ope),
    arm(2, "a", "treatment", est(0.11, 0.109, 0.111), ope),
  ]);

  it("has one A/B row per non-control arm", () => {
    const rows = abRows(e);
    expect(rows).toHaveLength(1);
    expect(rows[0].label).toBe("treatment:v1");
    expect(verdictOf(rows[0].comparison)).toBe("better");
  });

  it("has one off-policy row per estimator both arms have", () => {
    expect(opeRows(e).map((r) => r.label)).toEqual(["IPS", "SNIPS"]);
  });

  it("has no rows without results", () => {
    const [p] = groupExperiments([
      arm(1, "p", "control", null),
      arm(2, "p", "treatment", null),
    ]);
    expect(abRows(p)).toEqual([]);
    expect(opeRows(p)).toEqual([]);
  });
});

describe("formatting and axis", () => {
  it("formats changes, intervals and ticks", () => {
    expect(formatChange(0.012)).toBe("+1.20%");
    expect(formatChange(-0.0066)).toBe("-0.66%");
    expect(formatInterval(row("x", -0.031, 0.018).comparison)).toBe(
      "[-3.1, +1.8]",
    );
    expect(formatTick(0)).toBe("0%");
    expect(formatTick(0.02)).toBe("+2%");
    expect(formatTick(-0.005)).toBe("-0.5%");
  });

  it("picks a symmetric axis that fits every bar", () => {
    expect(axisFor([row("x", -0.056, 0.009)])).toEqual({
      max: 0.06,
      ticks: [-0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06],
    });
    expect(axisFor([]).max).toBeCloseTo(0.0075);
  });
});
