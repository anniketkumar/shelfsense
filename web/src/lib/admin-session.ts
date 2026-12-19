// The admin console's password check and login cookie. There is one admin password,
// read from the SHELFSENSE_ADMIN_PASSWORD environment variable (real user accounts are
// a non-goal). Used by src/proxy.ts and the login/logout server actions, so it only uses
// Web Crypto (crypto.subtle), which works everywhere Next.js runs server code.

/** The cookie that says "this browser typed the admin password". */
export const ADMIN_COOKIE = "shelfsense_admin";

/** How long a login lasts before the password is asked again: 8 hours. */
export const ADMIN_SESSION_SECONDS = 60 * 60 * 8;

/** Where visitors without a valid login are sent. */
export const ADMIN_LOGIN_PATH = "/admin/login";

const encoder = new TextEncoder();

/** The admin password, or null when it is not set (then nobody can log in). */
export function adminPassword(): string | null {
  const value = process.env.SHELFSENSE_ADMIN_PASSWORD;
  return value ? value : null;
}

function toBase64Url(bytes: ArrayBuffer): string {
  return Buffer.from(bytes).toString("base64url");
}

async function hmacKey(password: string): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "raw",
    encoder.encode(password),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

function message(expiresAt: number): Uint8Array<ArrayBuffer> {
  return encoder.encode(`shelfsense-admin:${expiresAt}`);
}

/**
 * True if `typed` is the admin password. Both sides are hashed first, so the
 * comparison takes the same time whatever was typed.
 */
export async function isAdminPassword(
  typed: string,
  password: string | null = adminPassword(),
): Promise<boolean> {
  if (!password) return false;
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(typed)),
    crypto.subtle.digest("SHA-256", encoder.encode(password)),
  ]);
  const x = new Uint8Array(a);
  const y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

/**
 * The cookie value after a good login: "<expiry>.<signature>". The signature is an
 * HMAC of the expiry time keyed with the password, so the cookie never holds the
 * password, can't be forged without it, and stops working when the password changes.
 */
export async function createSessionToken(
  password: string,
  nowSeconds: number = Math.floor(Date.now() / 1000),
): Promise<string> {
  const expiresAt = nowSeconds + ADMIN_SESSION_SECONDS;
  const signature = await crypto.subtle.sign(
    "HMAC",
    await hmacKey(password),
    message(expiresAt),
  );
  return `${expiresAt}.${toBase64Url(signature)}`;
}

/** True if the cookie value is a signed, unexpired login for this password. */
export async function isValidSessionToken(
  token: string | undefined,
  password: string | null = adminPassword(),
  nowSeconds: number = Math.floor(Date.now() / 1000),
): Promise<boolean> {
  if (!token || !password) return false;
  const match = /^(\d{1,12})\.([A-Za-z0-9_-]{43})$/.exec(token);
  if (!match) return false;
  const expiresAt = Number(match[1]);
  if (expiresAt <= nowSeconds) return false;
  // crypto.subtle.verify compares in constant time.
  return crypto.subtle.verify(
    "HMAC",
    await hmacKey(password),
    Buffer.from(match[2], "base64url"),
    message(expiresAt),
  );
}

/**
 * Where to go after logging in. Only admin pages are allowed, so a crafted link
 * like /admin/login?next=https://evil.example can't send the admin elsewhere.
 */
export function safeNextPath(next: string | null | undefined): string {
  if (
    next &&
    (next === "/admin" ||
      next.startsWith("/admin/") ||
      next.startsWith("/admin?")) &&
    !next.startsWith(ADMIN_LOGIN_PATH) &&
    !next.includes("\\")
  ) {
    return next;
  }
  return "/admin";
}
