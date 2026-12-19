import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { LoginForm, LoginFormSkeleton } from "@/components/admin";
import { Logo } from "@/components/ui";

export const metadata: Metadata = { title: "Admin login · ShelfSense" };

// Admin login: /admin/login. Every other /admin page sends visitors here until they
// type the admin password (see src/proxy.ts).
export default function AdminLoginPage() {
  return (
    <main className="bg-bg flex min-h-screen flex-1 items-center justify-center px-4 py-10">
      <div className="border-line rounded-box w-full max-w-[400px] border bg-white px-6 py-10 sm:px-9">
        <div className="mb-[26px]">
          <Logo />
        </div>
        <h1 className="text-[22px] font-semibold tracking-tight">
          Admin console
        </h1>
        <p className="text-muted mt-1 mb-[26px] text-[13px]">
          Enter the admin password to continue.
        </p>
        <Suspense fallback={<LoginFormSkeleton />}>
          <LoginForm />
        </Suspense>
        <p className="mt-6 text-center">
          <Link href="/" className="text-muted text-[13px] hover:underline">
            ← Back to the store
          </Link>
        </p>
      </div>
    </main>
  );
}
