// POST /api/events: the browser's clicks and add-to-carts (src/lib/track.ts).
// The browser can't call the API itself (it would need the API key, ADR-009),
// so this route passes the batch on to POST /v1/events with the key added.
// The API checks every event; its answer (202, or 422 for a bad event) is
// passed back. 502 means the API couldn't be reached.
import { ApiError, call, type Schemas } from "@/lib/api/client";
import { serverApi } from "@/lib/api/server";

/** sendBeacon refuses bodies over 64 KB; 50 events are far below that. */
const MAX_BODY_BYTES = 64 * 1024;

export async function POST(request: Request): Promise<Response> {
  const text = await request.text();
  if (text.length > MAX_BODY_BYTES) {
    return Response.json({ detail: "Too many events." }, { status: 413 });
  }
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return Response.json({ detail: "The body must be JSON." }, { status: 400 });
  }
  if (!isBatch(body)) {
    return Response.json(
      { detail: "Expected {events: [...]} with 1 to 50 events." },
      { status: 422 },
    );
  }

  try {
    await call(serverApi().POST("/v1/events", { body }));
    return new Response(null, { status: 202 });
  } catch (err) {
    if (err instanceof ApiError && err.kind === "http" && err.status) {
      return Response.json({ detail: err.message }, { status: err.status });
    }
    return Response.json(
      { detail: "The API could not be reached." },
      { status: 502 },
    );
  }
}

/** Only the outer shape; the API checks each event's fields. */
function isBatch(body: unknown): body is Schemas["EventBatch"] {
  if (!body || typeof body !== "object" || !("events" in body)) return false;
  const { events } = body;
  return Array.isArray(events) && events.length >= 1 && events.length <= 50;
}
