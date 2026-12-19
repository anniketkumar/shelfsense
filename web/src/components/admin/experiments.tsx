import { Skeleton } from "@/components/ui";
import {
  abRows,
  abVerdictText,
  formatDate,
  groupExperiments,
  opeRows,
  opeVerdict,
  verdictOf,
  type ChartRow,
  type Experiment,
  type Verdict,
} from "@/lib/admin-experiments";
import { loadExperiments } from "@/lib/admin-experiments-data";

import { ErrorBarChart } from "./error-bar-chart";

// Everything the experiments page shows: one card per experiment, with every
// arm (row of the `experiments` table), the A/B result and the off-policy
// estimates, each with a verdict sentence and an error-bar chart.
export async function Experiments() {
  const rows = await loadExperiments();
  const experiments = rows ? groupExperiments(rows) : [];
  return (
    <>
      <Header count={rows ? experiments.length : null} />
      {rows === null ? (
        <p
          id="experiments-unavailable"
          className="rounded-box border-terra-tint bg-terra-tint/40 text-terra border px-5 py-3 text-[13px]"
        >
          The experiments can&apos;t be loaded right now (the API or MySQL is
          down or slow). Reload the page to try again.
        </p>
      ) : experiments.length === 0 ? (
        <p className="rounded-box border-line text-muted border bg-white px-6 py-10 text-center text-[13px]">
          No experiments yet. Results appear here after{" "}
          <code>make simulate</code> saves them to MySQL.
        </p>
      ) : (
        <div className="space-y-5">
          {experiments.map((e) => (
            <ExperimentCard key={e.name} experiment={e} />
          ))}
        </div>
      )}
    </>
  );
}

function Header({ count }: { count: number | null }) {
  return (
    <div className="mb-6 flex flex-wrap items-baseline justify-between gap-4">
      <h1 className="text-[22px] font-semibold tracking-tight">Experiments</h1>
      {count !== null && (
        <p className="text-muted text-[13px]" id="experiments-total">
          {count} {count === 1 ? "experiment" : "experiments"}
        </p>
      )}
    </div>
  );
}

const PILL: Record<Verdict | "running" | "pending", [string, string]> = {
  better: ["Better", "bg-navy-tint text-navy"],
  worse: ["Worse", "bg-terra-tint text-terra"],
  inconclusive: ["Inconclusive", "bg-[#f8ecd2] text-[#7a5512]"],
  running: ["Running", "bg-navy-tint text-navy"],
  pending: ["No results yet", "bg-sand text-[#555]"],
};

function Pill({ kind }: { kind: keyof typeof PILL }) {
  const [label, colours] = PILL[kind];
  return (
    <span
      className={`shrink-0 rounded-full px-3 py-1 text-[12px] font-medium ${colours}`}
    >
      {label}
    </span>
  );
}

function ExperimentCard({ experiment: e }: { experiment: Experiment }) {
  const ab = abRows(e);
  const ope = opeRows(e);
  const level = Math.round(((ab[0] ?? ope[0])?.comparison.level ?? 0.95) * 100);
  const subtitle = [
    e.simulated ? "Simulated traffic" : e.hasResults ? "Real traffic" : null,
    `started ${formatDate(e.startedAt)}`,
    e.running ? "still running" : null,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <section
      className="rounded-box border-line border bg-white px-6 py-6"
      aria-labelledby={`exp-${e.name}`}
      data-experiment={e.name}
    >
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 id={`exp-${e.name}`} className="text-[16px] font-semibold">
            {e.name}
          </h2>
          <p className="text-muted mt-0.5 text-[12px]">{subtitle}</p>
        </div>
        {e.running ? (
          <Pill kind="running" />
        ) : (
          !e.hasResults && <Pill kind="pending" />
        )}
      </div>

      <ArmsTable experiment={e} />

      {!e.hasResults ? (
        <p className="text-muted mt-4 text-[13px]">
          The results of this experiment have not been saved yet.
        </p>
      ) : e.others.length === 0 ? (
        <p className="text-muted mt-4 text-[13px]">
          This experiment has only one arm, so there is nothing to compare it
          with.
        </p>
      ) : (
        <>
          {ab.length > 0 && (
            <Result
              title="A/B test"
              verdict={verdictOf(ab[0].comparison)}
              text={ab.map(abVerdictText).join(" ")}
              rows={ab}
              caption={`Change in click-through rate vs the control arm, with ${level}% confidence intervals`}
              note="Dot = best estimate. Bar = range the true value is likely in."
            />
          )}
          {ope.length > 0 && (
            <OpeResult experiment={e} rows={ope} level={level} />
          )}
        </>
      )}
    </section>
  );
}

function OpeResult({
  experiment: e,
  rows,
  level,
}: {
  experiment: Experiment;
  rows: ChartRow[];
  level: number;
}) {
  const { verdict, text } = opeVerdict(rows);
  return (
    <Result
      title={`Off-policy estimates · ${e.others[0].policy_version}`}
      verdict={verdict}
      text={text}
      rows={rows}
      caption={`Change in estimated value vs the control arm, with ${level}% confidence intervals`}
      note="Off-policy estimates replay logged data to guess how each policy would have done. Both arms are scored on the same data, so these intervals are approximate."
    />
  );
}

function Result({
  title,
  verdict,
  text,
  rows,
  caption,
  note,
}: {
  title: string;
  verdict: Verdict;
  text: string;
  rows: ChartRow[];
  caption: string;
  note: string;
}) {
  return (
    <div className="border-line mt-6 border-t pt-5" data-result={title}>
      <div className="mb-3 flex items-center justify-between gap-4">
        <h3 className="text-[14px] font-semibold">{title}</h3>
        <Pill kind={verdict} />
      </div>
      <p className="bg-sand/60 rounded-box mb-5 px-4 py-3 text-[14px]">
        <b className="font-semibold">Verdict:</b> {text}
      </p>
      <ErrorBarChart rows={rows} caption={caption} />
      <p className="text-muted mt-3 text-[12px]">{note}</p>
    </div>
  );
}

function ArmsTable({ experiment: e }: { experiment: Experiment }) {
  const pct = (x: number) => `${(x * 100).toFixed(2)}%`;
  return (
    <div
      tabIndex={0}
      role="region"
      aria-label={`Arms of ${e.name}`}
      className="mt-4 overflow-x-auto"
    >
      <table className="w-full min-w-[520px] text-[13px]">
        <caption className="sr-only">Arms of {e.name}</caption>
        <thead>
          <tr className="text-left text-[11px] tracking-wide text-faint uppercase">
            <th scope="col" className="py-2 pr-3 font-medium">
              Arm
            </th>
            <th scope="col" className="py-2 pr-3 font-medium">
              Policy
            </th>
            <th scope="col" className="py-2 pr-3 text-right font-medium">
              Items shown
            </th>
            <th scope="col" className="py-2 text-right font-medium">
              CTR [interval]
            </th>
          </tr>
        </thead>
        <tbody>
          {e.arms.map((a) => (
            <tr key={a.id} className="border-t border-[#f3efe8]">
              <td className="py-2 pr-3">
                {a.arm}
                {a === e.control && e.others.length > 0 && (
                  <span className="text-muted"> (baseline)</span>
                )}
              </td>
              <td className="py-2 pr-3">{a.policy_version}</td>
              <td className="py-2 pr-3 text-right tabular-nums">
                {a.results
                  ? a.results.impressions.toLocaleString("en-US")
                  : "–"}
              </td>
              <td className="py-2 text-right tabular-nums">
                {a.results
                  ? `${pct(a.results.ctr.value)} [${pct(a.results.ctr.ci_low)}, ${pct(a.results.ctr.ci_high)}]`
                  : "–"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ExperimentsSkeleton() {
  return (
    <>
      <Header count={null} />
      <Skeleton className="rounded-box mb-5 h-[420px]" />
      <Skeleton className="rounded-box h-[300px]" />
    </>
  );
}
