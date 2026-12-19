import { KpiCard, Skeleton } from "@/components/ui";
import {
  formatCount,
  formatMs,
  formatPercent,
  policiesByTraffic,
  policyLabel,
  type OverviewWindow,
} from "@/lib/admin-kpis";
import { loadOverview } from "@/lib/admin-overview";

import { AutoRefresh } from "./auto-refresh";
import { CtrChart } from "./ctr-chart";
import { HealthBox } from "./health-box";

const CARD_GRID = "grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-5";
const LOWER_GRID = "grid gap-4 lg:grid-cols-[1fr_300px]";

// Everything under the heading: the KPI cards, the CTR chart and the health box.
export async function Overview({ window }: { window: OverviewWindow }) {
  const { kpis, ready } = await loadOverview(window);
  const policies = kpis ? policiesByTraffic(kpis) : [];
  return (
    <>
      <AutoRefresh />
      {!kpis && (
        <p
          id="overview-unavailable"
          className="rounded-box border-terra-tint bg-terra-tint/40 text-terra mb-4 border px-5 py-3 text-[13px]"
        >
          The numbers can&apos;t be loaded right now (the API is down, or still
          counting this window). They will appear on the next refresh.
        </p>
      )}
      <div className={`${CARD_GRID} mb-4`}>
        {policies.length === 0 ? (
          <KpiCard
            label="Click-through rate"
            value={null}
            note="no items shown"
          />
        ) : (
          policies.map((p) => (
            <KpiCard
              key={p.policy}
              label={`CTR · ${policyLabel(p.policy).toLowerCase()}`}
              value={formatPercent(p.ctr, 2)}
              note={`${formatCount(p.clicks)} clicks · ${formatCount(p.impressions)} shown`}
            />
          ))
        )}
        <KpiCard
          label="Exploration share"
          value={kpis ? formatPercent(kpis.exploration_share) : null}
          note="of items shown"
        />
        <KpiCard
          label="Catalogue coverage"
          value={kpis ? formatPercent(kpis.coverage) : null}
          note="of products shown at least once"
        />
        <KpiCard
          label="p95 latency"
          value={kpis ? formatMs(kpis.latency_p95_ms) : null}
          note="/v1/recommend"
        />
      </div>
      <div className={LOWER_GRID}>
        {kpis ? (
          <CtrChart kpis={kpis} />
        ) : (
          <div className="rounded-box border-line h-[290px] border bg-white" />
        )}
        <HealthBox ready={ready} />
      </div>
    </>
  );
}

export function OverviewSkeleton() {
  return (
    <>
      <div className={`${CARD_GRID} mb-4`}>
        {Array.from({ length: 5 }, (_, i) => (
          <Skeleton key={i} className="rounded-box h-[124px]" />
        ))}
      </div>
      <div className={LOWER_GRID}>
        <Skeleton className="rounded-box h-[290px]" />
        <Skeleton className="rounded-box h-[290px]" />
      </div>
    </>
  );
}
