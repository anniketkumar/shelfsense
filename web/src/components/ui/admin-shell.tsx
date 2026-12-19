"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { LogoutButton } from "@/components/admin/logout-button";

import { Logo } from "./logo";

type NavItem = { label: string; href: string; icon: React.ReactNode };

const svg = (children: React.ReactNode) => (
  <svg
    viewBox="0 0 24 24"
    className="size-[18px] shrink-0"
    fill="none"
    stroke="currentColor"
    strokeWidth={1.6}
    aria-hidden="true"
  >
    {children}
  </svg>
);

export const ADMIN_NAV: NavItem[] = [
  {
    label: "Overview",
    href: "/admin",
    icon: svg(
      <>
        <rect x="4" y="4" width="6" height="8" rx="1" />
        <rect x="14" y="4" width="6" height="5" rx="1" />
        <rect x="4" y="15" width="6" height="5" rx="1" />
        <rect x="14" y="12" width="6" height="8" rx="1" />
      </>,
    ),
  },
  {
    label: "Catalogue",
    href: "/admin/catalogue",
    icon: svg(<path d="M5 7h14M5 12h14M5 17h14" />),
  },
  {
    label: "Experiments",
    href: "/admin/experiments",
    icon: svg(<path d="M10 4v6l-5 9h14l-5-9V4M9 4h6" />),
  },
  {
    label: "Models",
    href: "/admin/models",
    icon: svg(
      <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" />,
    ),
  },
];

const BOTTOM_NAV: NavItem[] = [
  {
    label: "Store",
    href: "/",
    icon: svg(<path d="M14 4h5v16h-5M10 8l-4 4 4 4M6 12h10" />),
  },
];

const LOGOUT_ICON = svg(<path d="M10 4H5v16h5M14 8l4 4-4 4M18 12H8" />);

// "/admin" is only active on itself; the others also stay active on their sub-pages.
export function isActive(pathname: string, href: string): boolean {
  if (href === "/admin") return pathname === "/admin";
  return pathname === href || pathname.startsWith(`${href}/`);
}

const NAV_ITEM =
  "flex h-[42px] shrink-0 items-center gap-3 rounded-xl px-3 font-medium";
const NAV_IDLE = "text-[#555] hover:bg-[#f3efe8]";

function NavLink({ item, active }: { item: NavItem; active: boolean }) {
  return (
    <Link
      href={item.href}
      aria-current={active ? "page" : undefined}
      className={`${NAV_ITEM} ${active ? "bg-navy text-white" : NAV_IDLE}`}
    >
      {item.icon}
      {item.label}
    </Link>
  );
}

// Left sidebar + page content for every admin page. On phones the sidebar becomes a
// top bar whose links scroll sideways.
export function AdminShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return (
    <div className="bg-bg flex min-h-full flex-1 flex-col lg:flex-row">
      <aside className="border-line flex flex-col border-b bg-white px-4 py-4 lg:min-h-screen lg:w-[236px] lg:shrink-0 lg:border-r lg:border-b-0 lg:px-[18px] lg:py-[26px]">
        <div className="px-2.5 pb-3 lg:pb-[30px]">
          <Logo href="/admin" suffix="admin" />
        </div>
        <nav
          aria-label="Admin"
          className="flex gap-1 overflow-x-auto lg:flex-1 lg:flex-col lg:overflow-visible"
        >
          {ADMIN_NAV.map((item) => (
            <NavLink
              key={item.href}
              item={item}
              active={isActive(pathname, item.href)}
            />
          ))}
          <div className="flex gap-1 lg:mt-auto lg:flex-col">
            {BOTTOM_NAV.map((item) => (
              <NavLink key={item.href} item={item} active={false} />
            ))}
            <LogoutButton
              className={`${NAV_ITEM} ${NAV_IDLE} cursor-pointer text-left`}
              icon={LOGOUT_ICON}
            />
          </div>
        </nav>
      </aside>
      <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-10 lg:py-[30px]">
        {children}
      </main>
    </div>
  );
}
