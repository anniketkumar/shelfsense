import type { Metadata } from "next";
import { Suspense } from "react";

import { Experiments, ExperimentsSkeleton } from "@/components/admin";

export const metadata: Metadata = { title: "Experiments · ShelfSense admin" };

// /admin/experiments: the A/B test and off-policy results saved in MySQL.
// A placeholder shows until the API has answered.
export default function AdminExperimentsPage() {
  return (
    <Suspense fallback={<ExperimentsSkeleton />}>
      <Experiments />
    </Suspense>
  );
}
