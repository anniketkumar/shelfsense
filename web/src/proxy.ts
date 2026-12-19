// Runs before every /admin request (Next.js "Proxy", the new name for middleware).
// Without a valid admin login cookie, the visitor is sent to the login page, which
// remembers the page they wanted in ?next=.
import { NextResponse, type NextRequest } from "next/server";

import {
  ADMIN_COOKIE,
  ADMIN_LOGIN_PATH,
  isValidSessionToken,
} from "@/lib/admin-session";

export async function proxy(request: NextRequest): Promise<NextResponse> {
  const { pathname, search } = request.nextUrl;
  if (pathname === ADMIN_LOGIN_PATH) return NextResponse.next();

  if (await isValidSessionToken(request.cookies.get(ADMIN_COOKIE)?.value)) {
    return NextResponse.next();
  }
  const login = new URL(ADMIN_LOGIN_PATH, request.url);
  login.searchParams.set("next", `${pathname}${search}`);
  return NextResponse.redirect(login);
}

export const config = {
  matcher: ["/admin", "/admin/:path*"],
};
