import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Build a small self-contained server in .next/standalone, used by docker/Dockerfile.web.
  output: "standalone",
  cacheComponents: true,
  partialPrefetching: true,
  // Don't write an AGENTS.md file or upgrade notes into web/ when `next dev` runs.
  agentRules: false,
  experimental: {
    agentUpgrade: false,
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
