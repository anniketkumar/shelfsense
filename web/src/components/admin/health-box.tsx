import { REFRESH_MS, type Readiness } from "@/lib/admin-kpis";

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="border-line flex items-center justify-between border-b py-2.5 text-[13px] last:border-b-0">
      <dt className="text-[#555]">{label}</dt>
      <dd className="font-medium">{value}</dd>
    </div>
  );
}

const upDown = (ok: boolean) => (ok ? "Up" : "Down");

// The "Health" box: what the API's /ready check says right now.
export function HealthBox({ ready }: { ready: Readiness | null }) {
  return (
    <section className="rounded-box border-line border bg-white px-6 py-5">
      <h2 className="mb-2 text-[15px] font-semibold">Health</h2>
      {ready ? (
        <dl>
          <Row
            label="Models loaded"
            value={ready.checks.models ? "Yes" : "No"}
          />
          <Row
            label="Serving mode"
            value={
              ready.serving_mode === "normal" ? "Normal" : "Best sellers only"
            }
          />
          <Row label="MySQL" value={upDown(ready.checks.mysql)} />
          <Row label="Redis" value={upDown(ready.checks.redis)} />
        </dl>
      ) : (
        <p className="text-terra py-2 text-[13px]">The API is not answering.</p>
      )}
      <p className="text-muted mt-3 text-[11px] leading-relaxed">
        Live from the API, refreshed every {REFRESH_MS / 1000} s
      </p>
    </section>
  );
}
