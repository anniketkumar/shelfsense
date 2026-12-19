"use client";

import { logOut } from "@/app/admin/actions";

// "Log out" in the admin sidebar. A form button (POST) rather than a link, so that
// Next.js link prefetching can never log the admin out by accident.
export function LogoutButton({
  className,
  icon,
}: {
  className: string;
  icon: React.ReactNode;
}) {
  return (
    <form action={logOut} className="contents">
      <button type="submit" className={className}>
        {icon}
        Log out
      </button>
    </form>
  );
}
