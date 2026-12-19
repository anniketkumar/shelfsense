import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createTracker,
  EVENTS_URL,
  FLUSH_DELAY_MS,
  listOf,
  MAX_BATCH,
  resetTrackerForTests,
  sendToServer,
  trackAddToCart,
  trackClick,
} from "./track";

const RID = "00000000-0000-4000-8000-000000000001";
const OTHER = "00000000-0000-4000-8000-000000000002";

function batches(send: ReturnType<typeof vi.fn>) {
  return send.mock.calls.map(
    ([body, leaving]) =>
      [JSON.parse(body as string).events, leaving] as [
        { product_id: string; type: string; ts: string }[],
        boolean,
      ],
  );
}

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  sessionStorage.clear();
  resetTrackerForTests();
});

describe("createTracker", () => {
  it("sends events together, one second after the first", () => {
    const send = vi.fn();
    const tracker = createTracker(send);
    tracker.track({ request_id: RID, product_id: "a", type: "click" });
    vi.advanceTimersByTime(500);
    tracker.track({ request_id: RID, product_id: "a", type: "add_to_cart" });
    expect(send).not.toHaveBeenCalled();

    vi.advanceTimersByTime(FLUSH_DELAY_MS - 500);
    const [[events, leaving]] = batches(send);
    expect(events.map((e) => e.type)).toEqual(["click", "add_to_cart"]);
    expect(events[0].ts).toMatch(/^\d{4}-\d\d-\d\dT.*Z$/);
    expect(leaving).toBe(false);
    expect(tracker.pending()).toBe(0);
  });

  it("never sends more than 50 events in one request", () => {
    const send = vi.fn();
    const tracker = createTracker(send);
    for (let i = 0; i < MAX_BATCH + 3; i++) {
      tracker.track({ request_id: RID, product_id: `p${i}`, type: "click" });
    }
    // The 50th event sends a full batch at once; the other 3 wait.
    expect(batches(send).map(([events]) => events.length)).toEqual([50]);
    vi.advanceTimersByTime(FLUSH_DELAY_MS);
    expect(batches(send).map(([events]) => events.length)).toEqual([50, 3]);
  });

  it("sends what is waiting at once when the page is left", () => {
    const send = vi.fn();
    const tracker = createTracker(send);
    tracker.track({ request_id: RID, product_id: "a", type: "click" });
    tracker.flush(true);
    expect(batches(send)).toEqual([[[expect.any(Object)], true]]);
    // The timer was cancelled: nothing is sent twice.
    vi.advanceTimersByTime(FLUSH_DELAY_MS);
    expect(send).toHaveBeenCalledOnce();
  });
});

describe("sendToServer", () => {
  it("uses sendBeacon when the page is closing", () => {
    const beacon = vi.fn(() => true);
    const fetchMock = vi.fn();
    vi.stubGlobal("navigator", { sendBeacon: beacon });
    vi.stubGlobal("fetch", fetchMock);
    sendToServer('{"events":[]}', true);
    expect(beacon).toHaveBeenCalledWith(EVENTS_URL, expect.any(Blob));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("falls back to fetch if the beacon is refused, and uses fetch otherwise", () => {
    vi.stubGlobal("navigator", { sendBeacon: () => false });
    const fetchMock = vi.fn(() => Promise.resolve(new Response(null)));
    vi.stubGlobal("fetch", fetchMock);
    sendToServer("a", true);
    sendToServer("b", false);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock).toHaveBeenCalledWith(
      EVENTS_URL,
      expect.objectContaining({ method: "POST", body: "b", keepalive: true }),
    );
  });

  it("ignores a failed send", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    expect(() => sendToServer("a", false)).not.toThrow();
    await vi.runAllTimersAsync();
  });
});

describe("trackClick and trackAddToCart", () => {
  function stubFetch() {
    const fetchMock = vi.fn<
      (url: string, init: RequestInit) => Promise<Response>
    >(() => Promise.resolve(new Response(null, { status: 202 })));
    vi.stubGlobal("fetch", fetchMock);
    return () =>
      fetchMock.mock.calls.flatMap(
        ([, init]) => JSON.parse(init.body as string).events,
      );
  }

  it("sends a click and an add-to-cart with the clicked list's request_id", () => {
    const sent = stubFetch();
    trackClick(RID, "a");
    expect(listOf("a")).toBe(RID);
    expect(trackAddToCart("a")).toBe(true);
    vi.advanceTimersByTime(FLUSH_DELAY_MS);
    expect(sent()).toEqual([
      expect.objectContaining({
        request_id: RID,
        product_id: "a",
        type: "click",
      }),
      expect.objectContaining({
        request_id: RID,
        product_id: "a",
        type: "add_to_cart",
      }),
    ]);
  });

  it("uses the list of the latest click on that product", () => {
    stubFetch();
    trackClick(RID, "a");
    trackClick(OTHER, "a");
    expect(listOf("a")).toBe(OTHER);
  });

  it("doesn't send an add-to-cart for a product not opened from a list", () => {
    const sent = stubFetch();
    expect(trackAddToCart("never-clicked")).toBe(false);
    vi.advanceTimersByTime(FLUSH_DELAY_MS);
    expect(sent()).toEqual([]);
  });

  it("remembers at most 50 products", () => {
    stubFetch();
    for (let i = 0; i < 55; i++) trackClick(RID, `p${i}`);
    expect(listOf("p0")).toBeNull();
    expect(listOf("p54")).toBe(RID);
  });

  it("sends waiting events when the tab is hidden", () => {
    const beacon = vi.fn(() => true);
    vi.stubGlobal("navigator", { sendBeacon: beacon });
    stubFetch();
    trackClick(RID, "a");
    window.dispatchEvent(new Event("pagehide"));
    expect(beacon).toHaveBeenCalledOnce();
  });
});
