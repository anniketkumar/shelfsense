import type { Metadata } from "next";
import { Suspense } from "react";

import { Overview, OverviewSkeleton, WindowPicker } from "@/components/admin";
import { parseWindow } from "@/lib/admin-kpis";

export const metadata: Metadata = { title: "Overview · ShelfSense admin" };

// Admin home: /admin (or /admin?window=1h / 7d). The heading and window switch
// show at once; the numbers fill in inside a Suspense box once the API answers.
export default function AdminOverviewPage({
  searchParams,
}: PageProps<"/admin">) {
  return (
    <>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-[22px] font-semibold tracking-tight">Overview</h1>
        <Suspense fallback={<WindowPicker current="24h" />}>
          <Picker searchParams={searchParams} />
        </Suspense>
      </div>
      <Suspense fallback={<OverviewSkeleton />}>
        <Numbers searchParams={searchParams} />
      </Suspense>
    </>
  );
}

type Params = PageProps<"/admin">["searchParams"];

async function Picker({ searchParams }: { searchParams: Params }) {
  return <WindowPicker current={parseWindow((await searchParams).window)} />;
}

async function Numbers({ searchParams }: { searchParams: Params }) {
  return <Overview window={parseWindow((await searchParams).window)} />;
}
