// What the admin experiments page asks the API for: every row of MySQL's
// `experiments` table, from GET /v1/admin/experiments. Runs on the Next.js
// server only, because the admin key must never reach a browser (ADR-009).
import "server-only";
import { io } from "next/cache";

import type { ExperimentArm } from "./admin-experiments";
import { call } from "./api/client";
import { serverApi } from "./api/server";

/** Every experiment arm, or null if the API is down, slow or answered an error. */
export async function loadExperiments(): Promise<ExperimentArm[] | null> {
  // API calls follow: make them for each visit, never at build time.
  await io();
  return call(serverApi().GET("/v1/admin/experiments"))
    .then((r) => r.experiments)
    .catch(() => null);
}
