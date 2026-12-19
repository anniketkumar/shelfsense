// Starts the built web app for the browser tests, the same way the Docker image
// does: the standalone server from `npm run build`. The standalone folder has no
// copy of the browser files (.next/static, public/), so they are copied in first.
import { cpSync, existsSync } from "node:fs";
import { spawn } from "node:child_process";

const server = ".next/standalone/server.js";
if (!existsSync(server)) {
  console.error("No build found. Run `npm run build` first.");
  process.exit(1);
}
cpSync(".next/static", ".next/standalone/.next/static", { recursive: true });
if (existsSync("public")) {
  cpSync("public", ".next/standalone/public", { recursive: true });
}

const child = spawn(process.execPath, [server], { stdio: "inherit" });
child.on("exit", (code) => process.exit(code ?? 0));
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => child.kill(signal));
}
