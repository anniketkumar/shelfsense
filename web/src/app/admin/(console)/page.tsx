import type { Metadata } from "next";

export const metadata: Metadata = { title: "Overview · ShelfSense admin" };

// Admin home: /admin. Only a heading for now; the overview page fills it in.
export default function AdminOverviewPage() {
  return <h1 className="text-[22px] font-semibold tracking-tight">Overview</h1>;
}
