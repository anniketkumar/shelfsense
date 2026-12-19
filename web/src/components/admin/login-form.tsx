"use client";

import { useSearchParams } from "next/navigation";
import { useActionState } from "react";

import { logIn, type LoginState } from "@/app/admin/actions";

const initial: LoginState = { error: null };

// The password box and "Sign in" button. The page the visitor wanted (from ?next=)
// rides along in a hidden field, so they land back on it after logging in.
export function LoginForm() {
  const next = useSearchParams().get("next") ?? "/admin";
  const [state, action, pending] = useActionState(logIn, initial);
  return (
    <form action={action}>
      <input type="hidden" name="next" value={next} />
      <label htmlFor="admin-password" className="text-[13px] font-medium">
        Password
      </label>
      <input
        id="admin-password"
        name="password"
        type="password"
        required
        autoFocus
        autoComplete="current-password"
        aria-invalid={state.error ? true : undefined}
        aria-describedby={state.error ? "admin-login-error" : undefined}
        className="border-line focus:border-navy mt-2 h-[42px] w-full rounded-xl border bg-white px-3.5 text-sm outline-none"
      />
      {state.error && (
        <p
          id="admin-login-error"
          role="alert"
          className="text-terra mt-2 text-[13px]"
        >
          {state.error}
        </p>
      )}
      <button
        type="submit"
        disabled={pending}
        className="bg-navy mt-5 h-[44px] w-full rounded-full text-sm font-medium text-white disabled:opacity-60"
      >
        {pending ? "Signing in…" : "Sign in"}
      </button>
    </form>
  );
}

/** Same size as the form, shown for a moment while it loads. */
export function LoginFormSkeleton() {
  return <div className="h-[131px]" aria-hidden="true" />;
}
