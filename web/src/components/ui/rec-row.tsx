"use client";

import { Children, useRef } from "react";

import { ProductCardSkeleton } from "./skeleton";

type RecRowProps = {
  title: string;
  subtitle?: string;
  /** Right side of the heading, for example the exploration toggle or a "See all" link. */
  action?: React.ReactNode;
  /** Shows placeholder cards instead of children. */
  loading?: boolean;
  /** How many placeholder cards to show while loading. */
  skeletonCount?: number;
  children?: React.ReactNode;
};

// One card's width: about 2.3 cards on a phone (so the cut-off card hints "scroll me"),
// 4 on a tablet and 6 on a laptop. The gaps are taken out so the cards fill the row exactly.
const ITEM =
  "w-[42%] shrink-0 snap-start sm:w-[calc((100%-3*18px)/4)] lg:w-[calc((100%-5*18px)/6)]";

export function RecRow({
  title,
  subtitle,
  action,
  loading = false,
  skeletonCount = 6,
  children,
}: RecRowProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const items = loading
    ? Array.from({ length: skeletonCount }, (_, i) => (
        <ProductCardSkeleton key={i} />
      ))
    : Children.toArray(children);

  function scrollNext() {
    const el = scroller.current;
    if (!el) return;
    el.scrollBy({ left: el.clientWidth, behavior: "smooth" });
  }

  return (
    <section
      aria-label={title}
      aria-busy={loading || undefined}
      className="mb-12"
    >
      <div className="mb-4 flex flex-wrap items-end justify-between gap-x-4 gap-y-3">
        <div>
          <h2 className="text-[22px] font-semibold tracking-tight">{title}</h2>
          {subtitle && <p className="text-muted text-xs">{subtitle}</p>}
        </div>
        {action}
      </div>
      <div className="relative">
        <div
          ref={scroller}
          data-testid="rec-row-scroller"
          className="-mx-4 flex snap-x snap-mandatory scroll-px-4 gap-[18px] overflow-x-auto px-4 [scrollbar-width:none] sm:mx-0 sm:scroll-px-0 sm:px-0"
        >
          {items.map((item, i) => (
            <div key={i} className={ITEM}>
              {item}
            </div>
          ))}
        </div>
        {!loading && items.length > 6 && (
          <button
            type="button"
            onClick={scrollNext}
            aria-label={`More in ${title}`}
            className="border-line absolute top-[38%] -right-5 hidden size-10 items-center justify-center rounded-full border bg-white shadow-[0_2px_10px_rgba(0,0,0,0.06)] lg:flex"
          >
            <svg
              viewBox="0 0 24 24"
              className="size-4"
              fill="none"
              stroke="currentColor"
              strokeWidth={1.8}
              aria-hidden="true"
            >
              <path d="M9 6l6 6-6 6" />
            </svg>
          </button>
        )}
      </div>
    </section>
  );
}
