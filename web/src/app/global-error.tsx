"use client";

import "./globals.css";

// Last-resort error page, used only when the root layout itself fails. It
// replaces the whole document, so it brings its own <html> and <body> and
// keeps to plain markup.
export default function GlobalError({ retry }: { retry: () => void }) {
  return (
    <html lang="en">
      <head>
        <title>Something went wrong · ShelfSense</title>
      </head>
      <body className="flex min-h-screen items-center justify-center p-6 font-sans">
        <main className="bg-hero max-w-[560px] rounded-[22px] px-6 py-12 text-center sm:px-10">
          <h1 className="text-[26px] leading-tight font-semibold tracking-tight">
            Something went wrong
          </h1>
          <p className="text-muted mt-3 text-sm">
            The store didn&apos;t load. Please try again.
          </p>
          <button
            type="button"
            onClick={() => retry()}
            className="bg-navy mt-7 inline-flex h-11 items-center rounded-full px-6 text-sm font-medium text-white hover:opacity-90"
          >
            Try again
          </button>
        </main>
      </body>
    </html>
  );
}
