"use client";

import { useEffect } from "react";

import { MessagePanel } from "@/components/ui";

const TRY_AGAIN =
  "border-line inline-flex h-11 items-center rounded-full border bg-white px-6 text-sm font-medium hover:border-navy";

// Error boundary for the admin pages: a crash shows this box inside the
// sidebar layout, so the other admin pages stay one click away.
export default function AdminError({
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
    <MessagePanel
      kicker="Error"
      title="Something went wrong"
      homeHref="/admin"
      homeLabel="Back to overview"
      actions={
        <button type="button" onClick={() => retry()} className={TRY_AGAIN}>
          Try again
        </button>
      }
    >
      This admin page didn&apos;t load properly. Please try again.
    </MessagePanel>
  );
}
