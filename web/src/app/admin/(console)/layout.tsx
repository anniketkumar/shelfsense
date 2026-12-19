import { AdminShell } from "@/components/ui";

// Sidebar + content for the admin pages. The login page sits outside this folder,
// so it has no sidebar.
export default function AdminLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return <AdminShell>{children}</AdminShell>;
}
