"use client";

import { useEffect } from "react";

import { MessagePanel, StoreShell } from "@/components/ui";

const TRY_AGAIN =
  "border-line inline-flex h-11 items-center rounded-full border bg-white px-6 text-sm font-medium hover:border-navy";

// Error boundary for the store: if a page crashes while drawing, the visitor
// sees this box (inside the normal header and footer) instead of a blank page.
// "Try again" asks the server for the page again and redraws it.
export default function StoreError({
  error,
  retry,
}: {
  error: Error & { digest?: string };
  retry: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <StoreShell>
      <MessagePanel
        kicker="Error"
        title="Something went wrong"
        actions={
          <button type="button" onClick={() => retry()} className={TRY_AGAIN}>
            Try again
          </button>
        }
      >
        This page didn&apos;t load properly. Please try again.
      </MessagePanel>
    </StoreShell>
  );
}
