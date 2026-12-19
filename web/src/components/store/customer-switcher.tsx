"use client";

import { useEffect, useId, useRef, useState, useTransition } from "react";

import { chooseDemoCustomer } from "@/app/actions";
import {
  customerDetails,
  initials,
  NEW_VISITOR,
  splitDisplayName,
  type DemoCustomer,
} from "@/lib/demo-customer";

type CustomerSwitcherProps = {
  customers: DemoCustomer[];
  /** The chosen customer's id, or null for a new visitor. */
  currentId: string | null;
};

// On phones the list lines up with the right edge of the header (past the
// cart button: 42px wide + 12px gap), so it never runs off the left side.
// Badge colours for customers after the chosen one: navy tint, terracotta tint, sand.
const BADGE_TINTS = [
  "bg-navy-tint text-navy",
  "bg-terra-tint text-terra",
  "bg-sand text-[#7a5512]",
];

function Check() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="text-ink ml-auto size-4 shrink-0"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      aria-hidden="true"
    >
      <path d="M5 12l5 5 9-10" />
    </svg>
  );
}

/**
 * The header pill that says who you are shopping as, and opens a list of demo
 * customers plus "New visitor". Picking one stores it in a cookie (on the
 * server) and the page reloads its recommendations for that customer.
 */
export function CustomerSwitcher({
  customers,
  currentId,
}: CustomerSwitcherProps) {
  const [open, setOpen] = useState(false);
  const [pending, startTransition] = useTransition();
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const menuId = useId();
  const hintId = useId();

  const current = customers.find((c) => c.id === currentId) ?? null;
  const currentName = current
    ? splitDisplayName(current.display_name).name
    : "New visitor";

  // Close when clicking outside the switcher or pressing Escape.
  useEffect(() => {
    if (!open) return;
    function onPointerDown(e: PointerEvent) {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
        button.current?.focus();
      }
    }
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  function choose(choice: string) {
    setOpen(false);
    if (choice === (currentId ?? NEW_VISITOR)) return;
    startTransition(() => chooseDemoCustomer(choice));
  }

  return (
    <div ref={root} className="relative">
      <button
        ref={button}
        type="button"
        aria-haspopup="true"
        aria-expanded={open}
        aria-controls={menuId}
        aria-describedby={hintId}
        aria-busy={pending || undefined}
        onClick={() => setOpen((o) => !o)}
        className="flex h-[42px] items-center gap-2.5 rounded-full border border-[#e2dcd2] bg-white pr-4 pl-1.5 text-sm font-medium"
      >
        <span
          className={`flex size-[30px] items-center justify-center rounded-full text-[11px] font-semibold ${
            current ? "bg-navy text-white" : "bg-[#f1ece4] text-ink"
          }`}
          aria-hidden="true"
        >
          {current ? initials(currentName) : "+"}
        </span>
        {/* The button's name is its own text, "Shopping as Mei Lin" (the first
            part is read out but not shown; on a phone only the initials are
            shown). "Change demo customer" is read out after it as a hint. */}
        <span className="sr-only">Shopping as</span>{" "}
        <span className="sr-only max-w-[140px] truncate sm:not-sr-only">
          {currentName}
        </span>
        <svg
          viewBox="0 0 10 6"
          className={`size-2.5 transition-transform ${open ? "rotate-180" : ""}`}
          fill="currentColor"
          aria-hidden="true"
        >
          <path d="M0 0h10L5 6z" />
        </svg>
      </button>
      <span id={hintId} hidden>
        Change demo customer
      </span>

      {open && (
        <div
          id={menuId}
          className="border-line absolute top-[calc(100%+12px)] -right-[54px] z-20 sm:right-0 w-[min(330px,calc(100vw-32px))] rounded-[18px] border bg-white p-2.5 shadow-[0_12px_32px_rgba(29,29,27,0.08)]"
        >
          <p className="px-2.5 pt-1.5 pb-2 text-[11px] font-medium tracking-[0.06em] text-faint uppercase">
            Shop as a demo customer
          </p>
          <ul className="max-h-[60vh] overflow-y-auto">
            {customers.map((c, i) => {
              const { name } = splitDisplayName(c.display_name);
              const selected = c.id === currentId;
              const details = customerDetails(c);
              return (
                <li key={c.id}>
                  <button
                    type="button"
                    aria-current={selected || undefined}
                    onClick={() => choose(c.id)}
                    className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2.5 text-left ${
                      selected ? "bg-sand" : "hover:bg-[#f7f3ed]"
                    }`}
                  >
                    <span
                      className={`flex size-[30px] shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
                        selected
                          ? "bg-navy text-white"
                          : BADGE_TINTS[i % BADGE_TINTS.length]
                      }`}
                      aria-hidden="true"
                    >
                      {initials(name)}
                    </span>
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium">
                        {name}
                      </span>
                      {details && (
                        <span className="text-muted block truncate text-xs">
                          {details}
                        </span>
                      )}
                    </span>
                    {selected && <Check />}
                  </button>
                </li>
              );
            })}
          </ul>
          <div className="border-line mx-2.5 my-2 border-t" />
          <button
            type="button"
            aria-current={currentId === null || undefined}
            onClick={() => choose(NEW_VISITOR)}
            className={`flex w-full items-center gap-3 rounded-xl px-2.5 py-2.5 text-left ${
              currentId === null ? "bg-sand" : "hover:bg-[#f7f3ed]"
            }`}
          >
            <span
              className="text-ink flex size-[30px] shrink-0 items-center justify-center rounded-full bg-[#f1ece4] text-sm"
              aria-hidden="true"
            >
              +
            </span>
            <span className="min-w-0">
              <span className="block text-sm font-medium">New visitor</span>
              <span className="text-muted block text-xs">
                No history, see what a first-time shopper gets
              </span>
            </span>
            {currentId === null && <Check />}
          </button>
        </div>
      )}
    </div>
  );
}
