// What the admin overview page asks the API for: the KPIs of one window and
// the API's health (/ready). Runs on the Next.js server only, because the
// admin key must never reach a browser (ADR-009).
import "server-only";
import { io } from "next/cache";

import type { Kpis, OverviewWindow, Readiness } from "./admin-kpis";
import { call } from "./api/client";
import { serverApi } from "./api/server";

export type Overview = {
  /** Null if the API is down, slow, or still counting this window for the first time. */
  kpis: Kpis | null;
  /** Null if the API did not answer /ready. */
  ready: Readiness | null;
};

export async function loadOverview(window: OverviewWindow): Promise<Overview> {
  // API calls follow: make them for each visit, never at build time.
  await io();
  const api = serverApi();
  const [kpis, ready] = await Promise.all([
    call(api.GET("/v1/admin/kpis", { params: { query: { window } } })).catch(
      () => null,
    ),
    // /ready answers 503 when something is down, with the same body; read it either way.
    api
      .GET("/ready")
      .then((r) => r.data ?? r.error ?? null)
      .catch(() => null),
  ]);
  return { kpis, ready };
}
