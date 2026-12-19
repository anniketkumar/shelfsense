// GET /api/health: answers {"status": "ok"} while the web server is running.
// Docker's healthcheck and CI use it to know the app is up.
export function GET() {
  return Response.json({ status: "ok" });
}
