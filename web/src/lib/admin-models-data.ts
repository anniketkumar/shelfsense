// What the admin models page asks the API for: the model versions it loaded
// (GET /v1/admin/models) and its health (/ready, for the serving mode). Runs on
// the Next.js server only, because the admin key must never reach a browser
// (ADR-009).
import "server-only";
import { io } from "next/cache";

import type { Readiness } from "./admin-kpis";
import { DEFAULT_MLFLOW_URL, type ModelInfo } from "./admin-models";
import { call } from "./api/client";
import { serverApi } from "./api/server";

export type ModelsView = {
  /** Null if the API is down, slow or answered an error. */
  models: ModelInfo[] | null;
  /** Null if the API did not answer /ready. */
  ready: Readiness | null;
  /** Where the "View in MLflow" links point: SHELFSENSE_MLFLOW_URL. */
  mlflowUrl: string;
};

export async function loadModels(): Promise<ModelsView> {
  // API calls follow: make them for each visit, never at build time.
  await io();
  const api = serverApi();
  const [models, ready] = await Promise.all([
    call(api.GET("/v1/admin/models"))
      .then((r) => r.models)
      .catch(() => null),
    // /ready answers 503 when something is down, with the same body; read it either way.
    api
      .GET("/ready")
      .then((r) => r.data ?? r.error ?? null)
      .catch(() => null),
  ]);
  return {
    models,
    ready,
    mlflowUrl: process.env.SHELFSENSE_MLFLOW_URL || DEFAULT_MLFLOW_URL,
  };
}
