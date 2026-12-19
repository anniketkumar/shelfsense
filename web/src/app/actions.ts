"use server";

import { cookies } from "next/headers";

import {
  CUSTOMER_COOKIE,
  CUSTOMER_COOKIE_MAX_AGE,
  isValidCustomerChoice,
} from "@/lib/demo-customer";

/**
 * Stores the visitor's pick from the demo customer switcher in a cookie.
 * Setting a cookie in a server action makes Next.js re-render the page on the
 * server, so the recommendations for the new customer appear straight away.
 */
export async function chooseDemoCustomer(choice: string): Promise<void> {
  if (!isValidCustomerChoice(choice)) {
    throw new Error("Not a valid demo customer.");
  }
  const jar = await cookies();
  jar.set(CUSTOMER_COOKIE, choice, {
    path: "/",
    maxAge: CUSTOMER_COOKIE_MAX_AGE,
    sameSite: "lax",
    // Only the server reads it. Not marked Secure: it holds a demo id, not a
    // login, and the demo also runs over plain http (docker compose).
    httpOnly: true,
  });
}
