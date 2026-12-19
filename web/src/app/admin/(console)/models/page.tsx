import type { Metadata } from "next";
import { Suspense } from "react";

import { Models, ModelsSkeleton } from "@/components/admin";

export const metadata: Metadata = { title: "Models · ShelfSense admin" };

// /admin/models: which registered model version the API serves for each
// component, when it was promoted, and a link to it in MLflow.
// A placeholder shows until the API has answered.
export default function AdminModelsPage() {
  return (
    <Suspense fallback={<ModelsSkeleton />}>
      <Models />
    </Suspense>
  );
}
