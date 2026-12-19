// Reads the demo customer cookie on the server.
import "server-only";
import { cookies } from "next/headers";

import { CUSTOMER_COOKIE, parseCustomerCookie } from "./demo-customer";

/** The chosen demo customer's id, or null for a new visitor. */
export async function currentCustomerId(): Promise<string | null> {
  const jar = await cookies();
  return parseCustomerCookie(jar.get(CUSTOMER_COOKIE)?.value);
}
