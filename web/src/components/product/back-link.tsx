"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";

/**
 * "← Back". Goes back to the page the visitor came from when that page is in
 * this store (for example the home page row they clicked). When they arrived
 * from somewhere else (a shared link, a new tab), it opens the home page
 * instead, so the link never leaves the store or does nothing.
 */
export function BackLink() {
  const router = useRouter();

  function goBack(event: React.MouseEvent<HTMLAnchorElement>) {
    // Let Ctrl/Cmd-click open the home page in a new tab as usual.
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0)
      return;
    if (cameFromThisStore()) {
      event.preventDefault();
      router.back();
    }
  }

  return (
    <Link
      href="/"
      onClick={goBack}
      className="text-ink hover:text-navy inline-flex items-center gap-1.5 text-[13px] font-medium"
    >
      <span aria-hidden="true">←</span> Back
    </Link>
  );
}

function cameFromThisStore(): boolean {
  if (window.history.length < 2 || !document.referrer) return false;
  try {
    return new URL(document.referrer).origin === window.location.origin;
  } catch {
    return false;
  }
}
