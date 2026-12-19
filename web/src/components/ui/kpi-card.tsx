// One number on the admin overview, for example "CTR · ranker only 3.41%".

type KpiCardProps = {
  label: string;
  /** Already formatted, for example "3.41%" or "44 ms". Null shows a dash. */
  value: string | null;
  /** Small grey line under the number. */
  note?: string;
};

export function KpiCard({ label, value, note }: KpiCardProps) {
  return (
    <div className="rounded-box border-line border bg-white px-5 py-[18px]">
      <p className="text-muted text-xs font-medium">{label}</p>
      <p className="mt-1 mb-0.5 text-[28px] font-semibold tracking-tight">
        {value ?? "–"}
      </p>
      {note && <p className="text-[11px] text-[#8a8a8a]">{note}</p>}
    </div>
  );
}
