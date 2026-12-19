"use client";

import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  chartRows,
  formatPercent,
  policiesByTraffic,
  policyLabel,
  type Kpis,
} from "@/lib/admin-kpis";

// Navy for the main policy, sand for the second (from the mockup), then greys.
export const LINE_COLOURS = ["#1f2f4a", "#d4a373", "#8a8a8a", "#b9b2a6"];

const AXIS = { fontSize: 10, fill: "#8a8a8a" };

function timeLabel(ms: number, window: Kpis["window"]): string {
  const date = new Date(ms);
  if (window === "7d" || window === "30d") {
    return date.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
  }
  return date.toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
  });
}

// "Click-through rate by policy": one line per policy over the chosen window,
// one point per time slot (5 min for 1 hour, 1 hour for 24 hours, 6 hours for
// 7 days). A slot where a policy showed nothing is a gap, not a 0%.
export function CtrChart({ kpis }: { kpis: Kpis }) {
  const policies = policiesByTraffic(kpis).map((p) => p.policy);
  const rows = chartRows(kpis);
  return (
    <section className="rounded-box border-line border bg-white px-6 pt-5 pb-4">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-[15px] font-semibold">
          Click-through rate by policy
        </h2>
        <ul className="flex flex-wrap gap-4 text-xs text-[#555]">
          {policies.map((policy, i) => (
            <li key={policy} className="flex items-center gap-2">
              <span
                aria-hidden="true"
                className="h-[3px] w-3.5 rounded-full"
                style={{ background: LINE_COLOURS[i % LINE_COLOURS.length] }}
              />
              {policyLabel(policy)}
            </li>
          ))}
        </ul>
      </div>
      {policies.length === 0 ? (
        <p className="text-muted flex h-[220px] items-center justify-center text-sm">
          No recommendations were shown in this window yet.
        </p>
      ) : (
        <div className="h-[220px]" data-testid="ctr-chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              margin={{ top: 4, right: 8, bottom: 0, left: -8 }}
            >
              <CartesianGrid stroke="#f0ebe3" vertical={false} />
              <XAxis
                dataKey="start"
                type="number"
                scale="time"
                domain={["dataMin", "dataMax"]}
                tickFormatter={(ms: number) => timeLabel(ms, kpis.window)}
                tick={AXIS}
                axisLine={false}
                tickLine={false}
                minTickGap={24}
              />
              <YAxis
                domain={["auto", "auto"]}
                tickFormatter={(v: number) => formatPercent(v) ?? ""}
                tick={AXIS}
                axisLine={false}
                tickLine={false}
                width={48}
              />
              <Tooltip
                labelFormatter={(ms) => timeLabel(Number(ms), kpis.window)}
                formatter={(value, name) => [
                  formatPercent(typeof value === "number" ? value : null, 2) ??
                    "–",
                  policyLabel(String(name)),
                ]}
                contentStyle={{
                  borderRadius: 12,
                  borderColor: "#ece6dc",
                  fontSize: 12,
                }}
              />
              {policies.map((policy, i) => (
                <Line
                  key={policy}
                  dataKey={policy}
                  name={policy}
                  stroke={LINE_COLOURS[i % LINE_COLOURS.length]}
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}
