import Link from "next/link";

import { WINDOWS, type OverviewWindow } from "@/lib/admin-kpis";

// The "1 hour / 24 hours / 7 days" switch at the top right. Plain links that
// change ?window= in the address, so a chosen window can be bookmarked.
export function WindowPicker({ current }: { current: OverviewWindow }) {
  return (
    <nav
      aria-label="Time window"
      className="border-line flex rounded-full border bg-white p-1 text-[13px]"
    >
      {WINDOWS.map((w) => {
        const active = w.value === current;
        return (
          <Link
            key={w.value}
            href={w.value === "24h" ? "/admin" : `/admin?window=${w.value}`}
            aria-current={active ? "page" : undefined}
            className={
              active
                ? "bg-navy rounded-full px-3.5 py-1.5 font-medium text-white"
                : "rounded-full px-3.5 py-1.5 text-[#555] hover:text-ink"
            }
          >
            {w.label}
          </Link>
        );
      })}
    </nav>
  );
}
