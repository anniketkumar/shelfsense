import Link from "next/link";

import { STORE_SECTIONS } from "@/components/ui";

/**
 * The last-resort fallback when the API can't be reached and no product list
 * was ever loaded: links to the store sections, which need no API to show.
 */
export function FallbackSections() {
  return (
    <ul className="grid grid-cols-2 gap-[18px] sm:grid-cols-4">
      {STORE_SECTIONS.map((section) => (
        <li key={section.label}>
          <Link
            href={section.href}
            className="bg-hero hover:bg-navy-tint flex h-28 items-center justify-center rounded-2xl text-base font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-navy"
          >
            {section.label}
          </Link>
        </li>
      ))}
    </ul>
  );
}
