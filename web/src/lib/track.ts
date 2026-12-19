// Sends the shopper's clicks and add-to-carts on recommended items to the API,
// so the bandit learns which picks people like (issue #55).
//
// How an event travels:
//   browser (this file) -> POST /api/events on our Next.js server
//   -> POST /v1/events on the API, with the API key the browser never sees (ADR-009)
//   -> one row in MySQL's `events` table + a bandit reward (0.2 click, 1.0 add-to-cart).
//
// Events wait in a short queue and go out together, at most 50 at a time (the
// API's limit), about a second after the first one. When the shopper closes the
// tab or switches away, whatever is still waiting goes out at once with
// navigator.sendBeacon, which the browser keeps sending even after the page is gone.
//
// Only items from a recommended list are tracked: each event carries the
// `request_id` of the list it was shown in, which is how the API finds the
// bandit's guess to correct.
import type { Schemas } from "./api/client";

export type TrackedEvent = Schemas["Event"];
export type EventType = TrackedEvent["type"];

/** Our own server's route that passes events on to the API. */
export const EVENTS_URL = "/api/events";
/** How long the first event waits for others to join it. */
export const FLUSH_DELAY_MS = 1000;
/** Most events in one request (POST /v1/events accepts 1 to 50). */
export const MAX_BATCH = 50;

/** Sends one batch. `leaving` is true when the page is closing. */
export type Sender = (body: string, leaving: boolean) => void;

export interface Tracker {
  /** Adds an event to the queue; it goes out with the next batch. */
  track(event: Omit<TrackedEvent, "ts">): void;
  /** Sends everything that is waiting now. */
  flush(leaving?: boolean): void;
  /** How many events are waiting. */
  pending(): number;
}

/** A queue of events with its own timer. The page uses one shared tracker. */
export function createTracker(
  send: Sender = sendToServer,
  delayMs = FLUSH_DELAY_MS,
): Tracker {
  let queue: TrackedEvent[] = [];
  let timer: ReturnType<typeof setTimeout> | null = null;

  function flush(leaving = false) {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    while (queue.length > 0) {
      const batch = queue.slice(0, MAX_BATCH);
      queue = queue.slice(MAX_BATCH);
      send(JSON.stringify({ events: batch }), leaving);
    }
  }

  return {
    track(event) {
      // The browser's clock, so the API stores when it really happened.
      queue.push({ ...event, ts: new Date().toISOString() });
      if (queue.length >= MAX_BATCH) flush();
      else timer ??= setTimeout(() => flush(), delayMs);
    },
    flush,
    pending: () => queue.length,
  };
}

/**
 * The real sender. On page leave it uses sendBeacon (a normal request could be
 * cancelled as the page closes); otherwise a normal fetch. `keepalive` lets the
 * fetch finish even if the shopper leaves while it is on its way. A failed send
 * is dropped: a lost click only means the bandit learns a little less.
 */
export function sendToServer(body: string, leaving: boolean): void {
  if (leaving && typeof navigator.sendBeacon === "function") {
    const blob = new Blob([body], { type: "application/json" });
    if (navigator.sendBeacon(EVENTS_URL, blob)) return;
  }
  fetch(EVENTS_URL, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => {});
}

let shared: Tracker | null = null;
let stopListening: AbortController | null = null;

/** The page's tracker. The first call also sets up the page-leave flush. */
function tracker(): Tracker {
  if (shared) return shared;
  const created = createTracker();
  shared = created;
  stopListening = new AbortController();
  const { signal } = stopListening;
  // "pagehide" fires when the tab closes or the shopper goes to another site;
  // "visibilitychange" to hidden when they switch tabs or apps (on phones the
  // page may never come back, so this is the last safe moment).
  window.addEventListener("pagehide", () => created.flush(true), { signal });
  document.addEventListener(
    "visibilitychange",
    () => {
      if (document.visibilityState === "hidden") created.flush(true);
    },
    { signal },
  );
  return created;
}

// ------------------------------------------------- which list a product came from
// A click opens the product page, and "Add to cart" there must send the same
// request_id. The pair is kept in sessionStorage (this tab only, gone when the
// tab closes), newest last, at most MAX_REMEMBERED products.
const LISTS_KEY = "shelfsense_lists";
const MAX_REMEMBERED = 50;

function rememberedLists(): Record<string, string> {
  try {
    const value: unknown = JSON.parse(
      sessionStorage.getItem(LISTS_KEY) ?? "{}",
    );
    return value && typeof value === "object"
      ? (value as Record<string, string>)
      : {};
  } catch {
    return {};
  }
}

function rememberList(productId: string, requestId: string): void {
  const lists = rememberedLists();
  delete lists[productId];
  lists[productId] = requestId;
  const kept = Object.entries(lists).slice(-MAX_REMEMBERED);
  try {
    sessionStorage.setItem(LISTS_KEY, JSON.stringify(Object.fromEntries(kept)));
  } catch {
    // Storage full or blocked (private mode): add-to-cart just won't be tracked.
  }
}

/** The request_id of the recommended list this product was last clicked in, if any. */
export function listOf(productId: string): string | null {
  return rememberedLists()[productId] ?? null;
}

// ------------------------------------------------------------------ public helpers
/** A recommended item was clicked. Remembers its list for the product page. */
export function trackClick(requestId: string, productId: string): void {
  rememberList(productId, requestId);
  tracker().track({
    request_id: requestId,
    product_id: productId,
    type: "click",
  });
}

/**
 * "Add to cart" was pressed. Sent only if the product was opened from a
 * recommended list; returns whether it was sent.
 */
export function trackAddToCart(productId: string): boolean {
  const requestId = listOf(productId);
  if (!requestId) return false;
  tracker().track({
    request_id: requestId,
    product_id: productId,
    type: "add_to_cart",
  });
  return true;
}

/** Only for tests: forget the shared tracker and its page-leave listeners. */
export function resetTrackerForTests(): void {
  stopListening?.abort();
  stopListening = null;
  shared = null;
}
