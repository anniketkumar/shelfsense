import Link from "next/link";

import { Logo } from "./logo";

// Store sections in the header. Where they lead is decided by the page tasks;
// for now each opens the search page filtered to that section.
export const STORE_SECTIONS = [
  { label: "Women", href: "/search?section=women" },
  { label: "Men", href: "/search?section=men" },
  { label: "Kids", href: "/search?section=kids" },
  { label: "Sport", href: "/search?section=sport" },
];

function SearchBox({ className = "" }: { className?: string }) {
  return (
    <form action="/search" role="search" className={className}>
      <label className="flex h-[42px] items-center gap-2.5 rounded-full bg-[#f1ece4] px-[18px] text-[#8a8a8a]">
        <svg
          viewBox="0 0 24 24"
          className="size-4 shrink-0"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
          aria-hidden="true"
        >
          <circle cx="11" cy="11" r="7" />
          <path d="M20 20l-4-4" />
        </svg>
        <span className="sr-only">Search products</span>
        <input
          type="search"
          name="q"
          placeholder="Search products"
          className="text-ink w-full bg-transparent text-sm outline-none placeholder:text-[#8a8a8a]"
        />
      </label>
    </form>
  );
}

function CartLink({ count }: { count: number }) {
  return (
    <Link
      href="/cart"
      aria-label={
        count > 0 ? `Cart, ${count} item${count === 1 ? "" : "s"}` : "Cart"
      }
      className="relative flex size-[42px] shrink-0 items-center justify-center rounded-full border border-[#e2dcd2] bg-white"
    >
      <svg
        viewBox="0 0 24 24"
        className="size-[18px]"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.8}
        aria-hidden="true"
      >
        <path d="M5 8h14l-1 12H6z" />
        <path d="M9 8V6a3 3 0 0 1 6 0v2" />
      </svg>
      {count > 0 && (
        <b className="bg-terra absolute -top-1 -right-1 flex size-[18px] items-center justify-center rounded-full text-[10px] text-white">
          {count > 9 ? "9+" : count}
        </b>
      )}
    </Link>
  );
}

type StoreHeaderProps = {
  cartCount?: number;
  /** Goes left of the cart, for example the demo customer switcher. */
  actions?: React.ReactNode;
};

export function StoreHeader({ cartCount = 0, actions }: StoreHeaderProps) {
  return (
    <header className="bg-bg border-line border-b px-4 pb-3 sm:px-6 lg:px-12 lg:pb-0">
      <div className="flex h-16 items-center gap-4 lg:h-[76px] lg:gap-9">
        <Logo />
        <nav
          aria-label="Store sections"
          className="hidden gap-[26px] font-medium lg:flex"
        >
          {STORE_SECTIONS.map((s) => (
            <Link key={s.label} href={s.href} className="hover:text-navy">
              {s.label}
            </Link>
          ))}
        </nav>
        <SearchBox className="ml-auto hidden w-full max-w-[360px] lg:block" />
        <div className="ml-auto flex items-center gap-3 lg:ml-0">
          {actions}
          <CartLink count={cartCount} />
        </div>
      </div>
      {/* Phones and tablets: search and sections move under the top bar. */}
      <div className="lg:hidden">
        <SearchBox />
        <nav
          aria-label="Store sections (small screens)"
          className="mt-3 flex gap-5 overflow-x-auto text-sm font-medium"
        >
          {STORE_SECTIONS.map((s) => (
            <Link key={s.label} href={s.href} className="shrink-0">
              {s.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}

export function StoreFooter() {
  return (
    <footer className="border-line flex flex-col gap-1 border-t px-4 py-[22px] text-xs text-[#8a8a8a] sm:flex-row sm:justify-between sm:px-6 lg:px-12">
      <span>shelfsense demo store</span>
      <span>Demo store with sample products. No real orders.</span>
    </footer>
  );
}

type StoreShellProps = StoreHeaderProps & { children: React.ReactNode };

// Header + page content + footer, for every store page.
export function StoreShell({ children, ...header }: StoreShellProps) {
  return (
    <div className="flex min-h-full flex-1 flex-col">
      <StoreHeader {...header} />
      <main className="flex-1 px-4 pt-6 pb-14 sm:px-6 lg:px-12 lg:pt-10">
        {children}
      </main>
      <StoreFooter />
    </div>
  );
}
