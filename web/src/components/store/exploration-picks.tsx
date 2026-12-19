"use client";

import { createContext, useContext, useState } from "react";

// Demo mode switch for the "Exploring" tags. The bandit sometimes puts an item
// in the list to learn about it (exploration); the tag shows which ones. The
// switch only hides or shows the tags, the list itself stays the same.

type ExplorationState = { show: boolean; setShow: (show: boolean) => void };

const ExplorationContext = createContext<ExplorationState | null>(null);

/** Wraps a row; while the switch is off, the "Exploring" tags inside are hidden. */
export function ExplorationPicks({ children }: { children: React.ReactNode }) {
  const [show, setShow] = useState(true);
  return (
    <ExplorationContext.Provider value={{ show, setShow }}>
      <div data-hide-exploring={show ? undefined : ""}>{children}</div>
    </ExplorationContext.Provider>
  );
}

/** The "Show exploration picks" switch. Must sit inside ExplorationPicks. */
export function ExplorationToggle() {
  const state = useContext(ExplorationContext);
  if (!state)
    throw new Error("ExplorationToggle must be inside ExplorationPicks");
  const { show, setShow } = state;
  return (
    <label className="flex cursor-pointer items-center gap-2.5 text-xs font-medium whitespace-nowrap">
      Show exploration picks
      <button
        type="button"
        role="switch"
        aria-checked={show}
        aria-label="Show exploration picks"
        onClick={() => setShow(!show)}
        className={`relative h-[22px] w-[38px] shrink-0 rounded-full transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy ${
          show ? "bg-navy" : "bg-[#d9d3c9]"
        }`}
      >
        <span
          className={`absolute top-[3px] left-[3px] size-4 rounded-full bg-white transition-transform ${
            show ? "translate-x-4" : ""
          }`}
        />
      </button>
    </label>
  );
}
