import { DataTable, Skeleton, type Column } from "@/components/ui";
import {
  componentDescription,
  componentLabel,
  formatPromoted,
  mlflowVersionUrl,
  type ModelInfo,
} from "@/lib/admin-models";
import { loadModels } from "@/lib/admin-models-data";

function columns(mlflowUrl: string): Column<ModelInfo>[] {
  return [
    {
      header: "Component",
      cell: (m) => (
        <span className="font-semibold">{componentLabel(m.name)}</span>
      ),
    },
    { header: "Model", cell: (m) => componentDescription(m.name) },
    {
      header: "Version",
      cell: (m) => (
        <span className="bg-navy-tint text-navy rounded-full px-2.5 py-1 text-[12px] font-medium">
          v{m.version}
        </span>
      ),
    },
    {
      header: "Alias",
      cell: (m) => (
        <span className="border-line rounded-full border px-2.5 py-1 text-[12px]">
          @{m.alias}
        </span>
      ),
    },
    {
      header: "Promoted",
      cell: (m) => formatPromoted(m.promoted_at),
      className: "text-muted",
    },
    {
      header: "",
      cell: (m) => (
        <a
          href={mlflowVersionUrl(mlflowUrl, m.name, m.version)}
          target="_blank"
          rel="noreferrer"
          className="font-medium underline underline-offset-2"
        >
          View
          <span className="sr-only">
            {" "}
            {componentLabel(m.name)} v{m.version}
          </span>{" "}
          in MLflow <span aria-hidden="true">↗</span>
        </a>
      ),
    },
  ];
}

// Everything the models page shows: the serving mode, one row per component
// the API loaded at startup, and how to change a version.
export async function Models() {
  const { models, ready, mlflowUrl } = await loadModels();
  return (
    <>
      <Header
        mode={
          ready
            ? ready.serving_mode === "normal"
              ? "full"
              : "best sellers only"
            : null
        }
      />
      {models === null ? (
        <p
          id="models-unavailable"
          className="rounded-box border-terra-tint bg-terra-tint/40 text-terra border px-5 py-3 text-[13px]"
        >
          The models can&apos;t be loaded right now (the API is down or slow).
          Reload the page to try again.
        </p>
      ) : (
        <DataTable
          columns={columns(mlflowUrl)}
          rows={models}
          rowKey={(m) => m.name}
          caption="Models the API serves"
          emptyMessage="No models are loaded. The API may still be starting; if this stays empty, loading failed and the store shows best sellers only (see the API log)."
        />
      )}
      <p className="text-muted mt-3 text-[12px]">
        Versions are read from the MLflow registry when the API starts. Promote
        with <code className="bg-sand rounded px-1.5 py-0.5">make promote</code>
        , then restart the API.
      </p>
    </>
  );
}

function Header({ mode }: { mode: string | null }) {
  return (
    <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
      <h1 className="text-[22px] font-semibold tracking-tight">Models</h1>
      {mode !== null && (
        <p
          id="serving-mode"
          className="bg-navy-tint text-navy rounded-full px-3 py-1 text-[12px] font-medium"
        >
          ● Serving mode: {mode}
        </p>
      )}
    </div>
  );
}

export function ModelsSkeleton() {
  return (
    <>
      <div className="mb-6 flex items-baseline justify-between">
        <h1 className="text-[22px] font-semibold tracking-tight">Models</h1>
      </div>
      <Skeleton className="rounded-box h-[200px]" />
    </>
  );
}
