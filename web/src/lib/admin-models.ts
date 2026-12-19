// Pure helpers for the admin models page: names, descriptions, dates and the
// "View in MLflow" address of each model the API serves.
import type { Schemas } from "./api/client";

export type ModelInfo = Schemas["ModelInfo"];

/** The registry used when SHELFSENSE_MLFLOW_URL is not set (same as the Python side). */
export const DEFAULT_MLFLOW_URL = "http://localhost:5000";

// What each component is, in words. The calibration has no row of its own: it is
// stored on the ranker's version, so it changes whenever the ranker does.
const COMPONENTS: Record<
  ModelInfo["name"],
  { label: string; description: string }
> = {
  retriever: { label: "Retriever", description: "Two-tower + FAISS index" },
  ranker: {
    label: "Ranker",
    description: "LightGBM + isotonic calibration",
  },
  "bandit-policy": { label: "Bandit policy", description: "LinUCB" },
};

export const componentLabel = (name: ModelInfo["name"]) =>
  COMPONENTS[name].label;
export const componentDescription = (name: ModelInfo["name"]) =>
  COMPONENTS[name].description;

/**
 * The MLflow page of one registered version, e.g.
 * http://localhost:5000/#/models/ranker/versions/2. The registered model has
 * the same name as the component (configs/serving.yaml).
 */
export function mlflowVersionUrl(
  base: string,
  name: string,
  version: string,
): string {
  const root = base.replace(/\/+$/, "");
  return `${root}/#/models/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}`;
}

const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/** "13 Dec 2026, 14:02 UTC". UTC, so the server and every reader agree. */
export function formatPromoted(iso: string): string {
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
}
