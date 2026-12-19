"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { REFRESH_MS } from "@/lib/admin-kpis";

// Re-renders the page on the server every 30 s (new numbers, same scroll
// position) while the tab is open. Shows nothing.
export function AutoRefresh({ everyMs = REFRESH_MS }: { everyMs?: number }) {
  const router = useRouter();
  useEffect(() => {
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") router.refresh();
    }, everyMs);
    return () => clearInterval(timer);
  }, [router, everyMs]);
  return null;
}
