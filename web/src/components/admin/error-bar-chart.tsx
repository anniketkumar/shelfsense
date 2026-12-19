// An error-bar chart: one row per estimate, a dot for the best guess and a bar
// for its confidence interval, around a dashed line at zero. Plain HTML
// positioned in percent, so it needs no chart library and stretches to fit.
import {
  axisFor,
  formatChange,
  formatInterval,
  formatTick,
  verdictOf,
  type ChartRow,
} from "@/lib/admin-experiments";

// On a phone the bar gets its own line under the label and the numbers;
// from "sm" up, label, bar and numbers sit side by side.
const GRID =
  "grid grid-cols-[1fr_auto] items-center gap-x-4 sm:grid-cols-[160px_1fr_170px]";
const TRACK = "relative col-span-2 order-3 sm:order-2 sm:col-span-1";
const RIGHT = "order-2 sm:order-3";

export function ErrorBarChart({
  rows,
  caption,
}: {
  rows: ChartRow[];
  caption: string;
}) {
  const { max, ticks } = axisFor(rows);
  // Where a value sits across the track, from 0% (left) to 100% (right).
  const at = (x: number) =>
    `${((Math.max(-max, Math.min(max, x)) + max) / (2 * max)) * 100}%`;
  return (
    <figure>
      <figcaption className="text-muted mb-3 text-[12px]">{caption}</figcaption>
      <ul>
        {rows.map((r) => {
          const c = r.comparison;
          const verdict = verdictOf(c);
          return (
            <li
              key={r.label}
              className={`${GRID} py-1.5 sm:h-12 sm:py-0`}
              aria-label={`${r.label}: ${formatChange(c.change)}, interval ${formatInterval(c)} percent, ${verdict}`}
            >
              <span className="order-1 truncate text-[14px]">{r.label}</span>
              <div className={`${TRACK} h-6 sm:h-full`} aria-hidden>
                <span className="absolute inset-y-0 left-1/2 border-l border-dashed border-[#c9c2b6]" />
                <span
                  className="bg-navy absolute top-1/2 h-[2px] -translate-y-1/2"
                  style={{
                    left: at(c.low),
                    right: `calc(100% - ${at(c.high)})`,
                  }}
                />
                {[c.low, c.high].map((x, i) => (
                  <span
                    key={i}
                    className="bg-navy absolute top-1/2 h-3.5 w-[2px] -translate-x-1/2 -translate-y-1/2"
                    style={{ left: at(x) }}
                  />
                ))}
                <span
                  className="border-terra absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 bg-white"
                  style={{ left: at(c.change) }}
                />
              </div>
              <span
                className={`${RIGHT} text-right text-[13px] whitespace-nowrap text-[#555] tabular-nums`}
              >
                {formatChange(c.change)} {formatInterval(c)}
              </span>
            </li>
          );
        })}
        <li className={`${GRID} mt-2`} aria-hidden>
          <span className="hidden sm:block" />
          <div className={`${TRACK} h-4`}>
            {ticks.map((t) => (
              <span
                key={t}
                className="absolute -translate-x-1/2 text-[11px] text-[#9a9a9a]"
                style={{ left: at(t) }}
              >
                {formatTick(t)}
              </span>
            ))}
          </div>
          <span className="hidden sm:order-3 sm:block" />
        </li>
      </ul>
    </figure>
  );
}
