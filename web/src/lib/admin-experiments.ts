// Pure helpers for the admin experiments page: group the rows of the
// `experiments` table (one row per arm) into experiments, compare each arm
// with the control arm, and turn the comparison into a plain-English verdict.
// No React and no fetching here, so it is easy to test.
import type { components } from "./api/schema";

export type ExperimentArm = components["schemas"]["ExperimentArm"];
export type Estimate = components["schemas"]["Estimate"];
type Estimator = components["schemas"]["OpeEstimate"]["estimator"];

/** All arms with the same `name`, the control arm first. */
export type Experiment = {
  name: string;
  control: ExperimentArm;
  /** The other arms, each compared with the control. Empty for a one-arm experiment. */
  others: ExperimentArm[];
  /** Every arm in the order shown: control first, then by id. */
  arms: ExperimentArm[];
  /** True while any arm has no end time yet. */
  running: boolean;
  /** True when every arm has results. */
  hasResults: boolean;
  /** True when any arm's traffic came from the simulator. */
  simulated: boolean;
  startedAt: string;
};

/**
 * Groups the rows by experiment name. The arm called "control" is the
 * baseline; without one, the arm with the lowest id is. Experiments keep the
 * API's order (newest first), judged by each experiment's first row.
 */
export function groupExperiments(rows: ExperimentArm[]): Experiment[] {
  const byName = new Map<string, ExperimentArm[]>();
  for (const row of rows) {
    const list = byName.get(row.name) ?? [];
    list.push(row);
    byName.set(row.name, list);
  }
  return [...byName.entries()].map(([name, list]) => {
    const sorted = [...list].sort((a, b) => a.id - b.id);
    const control = sorted.find((a) => a.arm === "control") ?? sorted[0];
    const others = sorted.filter((a) => a !== control);
    const arms = [control, ...others];
    return {
      name,
      control,
      others,
      arms,
      running: arms.some((a) => a.ended_at === null),
      hasResults: arms.every((a) => a.results !== null),
      simulated: arms.some((a) => a.results?.simulated === true),
      startedAt: arms.reduce(
        (min, a) => (a.started_at < min ? a.started_at : min),
        control.started_at,
      ),
    };
  });
}

/** How one arm did against the control, as a relative change (0.01 = +1%). */
export type Comparison = {
  change: number;
  low: number;
  high: number;
  level: number;
};

/**
 * The relative change of `arm` over `control`, with an interval.
 *
 * The table keeps each arm's own interval, not the interval of the
 * difference, so it is rebuilt here: half-widths of independent estimates add
 * like sides of a right triangle (sqrt(a² + b²)). That is exact for the A/B
 * test (separate shoppers in each arm). For off-policy estimates both arms are
 * scored on the same logged data, so the interval is only an approximation.
 * Null when the control value is not positive or the levels differ.
 */
export function compare(control: Estimate, arm: Estimate): Comparison | null {
  if (!(control.value > 0)) return null;
  if (control.confidence_level !== arm.confidence_level) return null;
  const half = (e: Estimate) => (e.ci_high - e.ci_low) / 2;
  const diff = arm.value - control.value;
  const margin = Math.hypot(half(control), half(arm));
  return {
    change: diff / control.value,
    low: (diff - margin) / control.value,
    high: (diff + margin) / control.value,
    level: control.confidence_level,
  };
}

export type Verdict = "better" | "worse" | "inconclusive";

/** "better"/"worse" only when the whole interval is on one side of zero. */
export function verdictOf(c: Comparison): Verdict {
  if (c.low > 0) return "better";
  if (c.high < 0) return "worse";
  return "inconclusive";
}

/** One row of an error-bar chart. */
export type ChartRow = { label: string; comparison: Comparison };

/** One row per non-control arm: its CTR against the control's. */
export function abRows(e: Experiment): ChartRow[] {
  const base = e.control.results;
  if (!base) return [];
  return e.others.flatMap((arm) => {
    const c = arm.results ? compare(base.ctr, arm.results.ctr) : null;
    return c ? [{ label: arm.policy_version, comparison: c }] : [];
  });
}

const ESTIMATOR_ORDER: Estimator[] = ["IPS", "SNIPS", "DM", "DR"];
export const ESTIMATOR_NAMES: Record<Estimator, string> = {
  IPS: "IPS",
  SNIPS: "SNIPS",
  DM: "Direct method",
  DR: "Doubly robust",
};

/**
 * One row per estimator that both arms have, for one non-control arm.
 * Off-policy estimates only make sense against one baseline, so this compares
 * the first non-control arm.
 */
export function opeRows(e: Experiment): ChartRow[] {
  const base = e.control.results;
  const arm = e.others[0]?.results;
  if (!base || !arm) return [];
  return ESTIMATOR_ORDER.flatMap((name) => {
    const a = base.ope.find((o) => o.estimator === name);
    const b = arm.ope.find((o) => o.estimator === name);
    const c = a && b ? compare(a, b) : null;
    return c ? [{ label: ESTIMATOR_NAMES[name], comparison: c }] : [];
  });
}

/** "-0.66%", "+1.20%". */
export function formatChange(x: number, digits = 2): string {
  const pct = (x * 100).toFixed(digits);
  return x > 0 ? `+${pct}%` : `${pct}%`;
}

/** "[-3.1, +1.8]" (percentage points of change, one decimal). */
export function formatInterval(c: Comparison): string {
  const f = (x: number) => {
    const s = (x * 100).toFixed(1);
    return x > 0 && s !== "0.0" ? `+${s}` : s;
  };
  return `[${f(c.low)}, ${f(c.high)}]`;
}

/** The verdict sentence for the A/B test of one arm. */
export function abVerdictText(row: ChartRow): string {
  const c = row.comparison;
  const size = `${(Math.abs(c.change) * 100).toFixed(2)}%`;
  const dir = c.change >= 0 ? "higher" : "lower";
  switch (verdictOf(c)) {
    case "better":
      return `${row.label} did better: its click-through rate was ${size} higher, and the whole interval is above zero.`;
    case "worse":
      return `${row.label} did worse: its click-through rate was ${size} lower, and the whole interval is below zero.`;
    default:
      return `No clear difference. ${row.label} was ${size} ${dir}, but the interval includes zero, so this could be chance.`;
  }
}

/** The overall verdict of several estimators, and its sentence. */
export function opeVerdict(rows: ChartRow[]): {
  verdict: Verdict;
  text: string;
} {
  const verdicts = rows.map((r) => verdictOf(r.comparison));
  const n = rows.length;
  const all =
    n === 4
      ? "All four"
      : n === 2
        ? "Both"
        : n === 3
          ? "All three"
          : `All ${n}`;
  if (verdicts.every((v) => v === "inconclusive")) {
    return {
      verdict: "inconclusive",
      text:
        n === 1
          ? "The estimator sees no clear difference from the control."
          : `${all} estimators agree: no clear difference from the control.`,
    };
  }
  for (const v of ["better", "worse"] as const) {
    if (verdicts.every((x) => x === v)) {
      return {
        verdict: v,
        text:
          n === 1
            ? `The estimator says ${v} than the control.`
            : `${all} estimators agree: ${v} than the control.`,
      };
    }
  }
  const named = (v: Verdict) =>
    rows.filter((_, i) => verdicts[i] === v).map((r) => r.label);
  const parts = [
    ...(["better", "worse"] as const)
      .filter((v) => named(v).length > 0)
      .map(
        (v) =>
          `${joinNames(named(v))} ${named(v).length === 1 ? "says" : "say"} ${v}`,
      ),
  ];
  const unsure = named("inconclusive");
  if (unsure.length > 0) {
    parts.push(
      `${joinNames(unsure)} ${unsure.length === 1 ? "sees" : "see"} no clear difference`,
    );
  }
  return {
    verdict: "inconclusive",
    text: `The estimators disagree: ${parts.join("; ")}.`,
  };
}

function joinNames(names: string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/**
 * The x axis of a chart: symmetric around zero, in steps that give at most
 * three ticks on each side. Returns the half-width and the tick values.
 */
export function axisFor(rows: ChartRow[]): { max: number; ticks: number[] } {
  const extent = Math.max(
    0.005,
    ...rows.flatMap((r) => [
      Math.abs(r.comparison.low),
      Math.abs(r.comparison.high),
    ]),
  );
  const steps = [0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5];
  const step = steps.find((s) => s * 3 >= extent) ?? Math.ceil(extent / 3);
  const max = step * 3;
  return { max, ticks: [-3, -2, -1, 0, 1, 2, 3].map((k) => k * step) };
}

/** "+2%", "-0.5%", "0%" for axis labels. */
export function formatTick(x: number): string {
  if (x === 0) return "0%";
  const pct = Number((x * 100).toFixed(2)).toString();
  return x > 0 ? `+${pct}%` : `${pct}%`;
}

/** "19 Dec 2026" (written out, because Intl's en-GB month names changed). */
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
export function formatDate(iso: string): string {
  const d = new Date(iso);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}
