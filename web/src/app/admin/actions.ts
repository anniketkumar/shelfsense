"use server";

import { cookies } from "next/headers";
import { redirect } from "next/navigation";

import {
  ADMIN_COOKIE,
  ADMIN_LOGIN_PATH,
  ADMIN_SESSION_SECONDS,
  adminPassword,
  createSessionToken,
  isAdminPassword,
  safeNextPath,
} from "@/lib/admin-session";

export type LoginState = { error: string | null };

/** The login form's action: checks the password, sets the cookie, opens the console. */
export async function logIn(
  _previous: LoginState,
  form: FormData,
): Promise<LoginState> {
  const password = adminPassword();
  if (!password) {
    return {
      error:
        "The admin console is switched off: SHELFSENSE_ADMIN_PASSWORD is not set on the server.",
    };
  }
  const typed = form.get("password");
  if (typeof typed !== "string" || !(await isAdminPassword(typed, password))) {
    return { error: "That password is not right. Please try again." };
  }
  const jar = await cookies();
  jar.set(ADMIN_COOKIE, await createSessionToken(password), {
    path: "/admin",
    maxAge: ADMIN_SESSION_SECONDS,
    sameSite: "lax",
    // Scripts in the page can't read it. Not marked Secure because the demo also
    // runs over plain http (docker compose).
    httpOnly: true,
  });
  const next = form.get("next");
  redirect(safeNextPath(typeof next === "string" ? next : null));
}

/** "Log out" in the admin sidebar: forgets the login and goes back to the login page. */
export async function logOut(): Promise<void> {
  const jar = await cookies();
  jar.delete({ name: ADMIN_COOKIE, path: "/admin" });
  redirect(ADMIN_LOGIN_PATH);
}
