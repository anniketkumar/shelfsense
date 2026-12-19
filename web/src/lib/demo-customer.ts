// Which demo customer the visitor is shopping as. There is no real sign-up
// (a non-goal), so the choice lives in a cookie that the header switcher sets.
// Shared by server and browser code, so it holds no secrets.
import type { components } from "@/lib/api/schema";

export type DemoCustomer = components["schemas"]["DemoCustomer"];

/** The cookie that holds the chosen demo customer's id. */
export const CUSTOMER_COOKIE = "shelfsense_customer";

/** Cookie value for "New visitor": no history, so the API shows cold-start picks. */
export const NEW_VISITOR = "new";

/** The cookie lasts 30 days, so a returning visitor keeps their choice. */
export const CUSTOMER_COOKIE_MAX_AGE = 60 * 60 * 24 * 30;

// Same rule as CustomerId in docs/openapi.yaml.
const CUSTOMER_ID = /^[A-Za-z0-9_-]{1,64}$/;

/**
 * Reads the cookie value. Anything missing or malformed counts as a new visitor,
 * so a hand-edited cookie can never reach the API as a bad customer_id.
 */
export function parseCustomerCookie(value: string | undefined): string | null {
  if (!value || value === NEW_VISITOR || !CUSTOMER_ID.test(value)) return null;
  return value;
}

/** True for a value the switcher may store: a customer id or NEW_VISITOR. */
export function isValidCustomerChoice(value: string): boolean {
  return value === NEW_VISITOR || CUSTOMER_ID.test(value);
}

/**
 * Splits a display name like "Mira (loves Knitwear)" into the name and the note
 * in brackets, for the two lines of the switcher.
 */
export function splitDisplayName(displayName: string): {
  name: string;
  note: string | null;
} {
  const match = /^(.*?)\s*\((.+)\)\s*$/.exec(displayName);
  if (!match || !match[1]) return { name: displayName.trim(), note: null };
  return { name: match[1], note: match[2] };
}

/** Up to two capital letters for the round badge: "Mei Lin" -> "ML", "Mira" -> "MI". */
export function initials(name: string): string {
  const words = name.split(/\s+/).filter(Boolean);
  if (words.length === 0) return "?";
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return (words[0][0] + words[1][0]).toUpperCase();
}

/** The grey second line: the note from the name, then the age band, if known. */
export function customerDetails(customer: DemoCustomer): string {
  const { note } = splitDisplayName(customer.display_name);
  const parts = [
    note,
    customer.segment,
    customer.age_bucket ? `Age ${customer.age_bucket}` : null,
  ].filter(Boolean);
  return parts.join(", ");
}
