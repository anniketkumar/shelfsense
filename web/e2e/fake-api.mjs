// A tiny stand-in for the ShelfSense API, used only by the browser tests in e2e/.
// It answers the routes the home page and the product page call, with a
// different list of products for each demo customer, so a test can see the
// list change.
// Run: node e2e/fake-api.mjs (port from FAKE_API_PORT, default 8765).
//
// Three made-up customer ids make /v1/recommend misbehave, so the tests can see
// the loading placeholders and the fallback (they are not in the demo list):
//   test-slow  answers after 700 ms
//   test-hang  answers after 5 s (longer than the web app waits)
//   test-down  answers 500
//
// POST /v1/events keeps every event it gets in memory; the tests read them back
// with GET /test/events (a route only this fake has).
//
// GET /v1/admin/kpis answers made-up but self-consistent numbers (the totals are
// the sums of the chart slots); ?window=7d answers 503 ("still counting"), so the
// tests can see the admin overview's error box. GET /ready says everything is up.
//
// GET /v1/products pages through a made-up catalogue of 43 products (newest
// first), filtered by ?category= (exact) and ?q= (every word must start a word
// of the name, like the real API). ?q=down answers 503, so the tests can see
// the admin catalogue's error box.
//
// GET /v1/admin/experiments answers six arms (rows) of three made-up experiments: the
// simulated A/B test as saved by `make save-experiments` (no clear difference),
// a running one with no results yet, and an older one where the bandit clearly
// won (A/B) while the off-policy estimators disagree.
//
// GET /v1/admin/models answers the three models the API serves (all @staging).
// POST /test/promote {name, version, promoted_at} changes one of them, as if
// `make promote` had run and the API had been restarted (a route only this fake has).
//
// Every product in the lists below has a product page. Two of them misbehave
// on "Similar items": demo-0002-5 has none (a new product) and demo-0002-4's
// similar items answer 500.
import { createServer } from "node:http";

const MODELS = [
  {
    name: "retriever",
    version: "1",
    alias: "staging",
    promoted_at: "2026-12-13T06:02:00Z",
  },
  {
    name: "ranker",
    version: "2",
    alias: "staging",
    promoted_at: "2026-12-13T10:40:00Z",
  },
  {
    name: "bandit-policy",
    version: "2",
    alias: "staging",
    promoted_at: "2026-12-18T13:15:00Z",
  },
];

const PORT = Number(process.env.FAKE_API_PORT) || 8765;

const est = (value, ci_low, ci_high) => ({
  value,
  ci_low,
  ci_high,
  confidence_level: 0.95,
});
const ope = (ips, snips, dm, dr) =>
  [
    ["IPS", ips],
    ["SNIPS", snips],
    ["DM", dm],
    ["DR", dr],
  ].map(([estimator, e]) => ({ estimator, ...e }));
const EXPERIMENTS = [
  {
    id: 6,
    name: "eps-greedy-live",
    arm: "treatment",
    policy_version: "epsilon_greedy:v1",
    started_at: "2026-12-19T08:00:00Z",
    ended_at: null,
    results: null,
  },
  {
    id: 5,
    name: "eps-greedy-live",
    arm: "control",
    policy_version: "ranker:v2",
    started_at: "2026-12-19T08:00:00Z",
    ended_at: null,
    results: null,
  },
  {
    id: 4,
    name: "sim-ab-ranker-vs-bandit",
    arm: "treatment",
    policy_version: "linucb:v2",
    started_at: "2026-12-19T04:23:34Z",
    ended_at: "2026-12-19T04:23:34Z",
    results: {
      simulated: true,
      impressions: 3472800,
      ctr: est(0.028679958, 0.028337659, 0.029022257),
      ope: ope(
        est(0.043438, 0.039942, 0.04738),
        est(0.043359, 0.03981, 0.047311),
        est(0.048969, 0.048594, 0.049345),
        est(0.043459, 0.039988, 0.047346),
      ),
    },
  },
  {
    id: 3,
    name: "sim-ab-ranker-vs-bandit",
    arm: "control",
    policy_version: "ranker:v2",
    started_at: "2026-12-19T04:23:34Z",
    ended_at: "2026-12-19T04:23:34Z",
    results: {
      simulated: true,
      impressions: 3469080,
      ctr: est(0.028871911, 0.028531788, 0.029212033),
      ope: ope(
        est(0.045038, 0.043317, 0.04689),
        est(0.045035, 0.043321, 0.046901),
        est(0.051162, 0.050793, 0.051533),
        est(0.045048, 0.043351, 0.046903),
      ),
    },
  },
  {
    id: 2,
    name: "linucb-vs-popular",
    arm: "control",
    policy_version: "popular:v1",
    started_at: "2026-12-14T02:00:00Z",
    ended_at: "2026-12-14T06:00:00Z",
    results: {
      simulated: true,
      impressions: 1200000,
      ctr: est(0.02, 0.0196, 0.0204),
      ope: ope(
        est(0.03, 0.028, 0.032),
        est(0.03, 0.0282, 0.0318),
        est(0.03, 0.0298, 0.0302),
        est(0.03, 0.0285, 0.0315),
      ),
    },
  },
  {
    id: 1,
    name: "linucb-vs-popular",
    arm: "treatment",
    policy_version: "linucb:v1",
    started_at: "2026-12-14T02:00:00Z",
    ended_at: "2026-12-14T06:00:00Z",
    results: {
      simulated: true,
      impressions: 1210000,
      ctr: est(0.0216, 0.0212, 0.022),
      ope: ope(
        est(0.0315, 0.029, 0.034),
        est(0.0312, 0.0292, 0.0332),
        est(0.0306, 0.0304, 0.0308),
        est(0.0308, 0.0292, 0.0324),
      ),
    },
  },
];

const CUSTOMERS = [
  {
    id: "demo-0001",
    display_name: "Mei Lin (loves Knitwear)",
    segment: null,
    age_bucket: "25-34",
  },
  {
    id: "demo-0002",
    display_name: "James Okafor (loves Trousers)",
    segment: null,
    age_bucket: "35-44",
  },
];

const UPPER = "Garment Upper body";
const LOWER = "Garment Lower body";
const FULL = "Garment Full body";

// [name, category, price]. "new" is the cold-start list for a new visitor.
const LISTS = {
  new: [
    ["Relaxed cotton tee", UPPER, 12.99],
    ["Straight jeans", LOWER, 32.99],
    ["Oversized hoodie", UPPER, 27.99],
    ["Pleated midi skirt", LOWER, 29.99],
    ["Chunky trainers", "Shoes", 49.99],
    ["Canvas tote bag", "Accessories", 14.99],
    ["Satin slip dress", FULL, 39.99],
    ["Linen-blend shirt", UPPER, 24.99],
  ],
  "demo-0001": [
    ["Ribbed knit cardigan", UPPER, 34.99],
    ["Fine-knit jumper", UPPER, 24.99],
    ["Wide-leg trousers", LOWER, 29.99],
    ["Linen-blend shirt", UPPER, 24.99],
    ["Satin slip dress", FULL, 39.99],
    ["Wool scarf", "Accessories", 19.99],
    ["Cable-knit vest", UPPER, 22.99],
    ["Leather-look loafers", "Shoes", 39.99],
  ],
  "demo-0002": [
    ["Wide-leg trousers", LOWER, 29.99],
    ["Chino trousers", LOWER, 27.99],
    ["Leather belt", "Accessories", 17.99],
    ["Oxford shirt", UPPER, 29.99],
    ["Suede chelsea boots", "Shoes", 59.99],
    ["Cargo trousers", LOWER, 32.99],
  ],
};

const TRENDING = [
  ["Oversized hoodie", UPPER, 27.99],
  ["Straight jeans", LOWER, 32.99],
  ["Chunky trainers", "Shoes", 49.99],
  ["Pleated midi skirt", LOWER, 29.99],
  ["Fine-knit jumper", UPPER, 24.99],
  ["Leather-look loafers", "Shoes", 39.99],
  ["Relaxed cotton tee", UPPER, 12.99],
];

// The bandit "explores" one item in Mei Lin's list, so the tag can be tested.
const EXPLORING = new Set(["demo-0001-3"]);

const product = (id, [name, category, price]) => ({
  id,
  name,
  category,
  price,
  image_url: null,
});

function recommend(body) {
  const key = body.customer_id in LISTS ? body.customer_id : "new";
  const k = Math.min(body.k ?? 12, LISTS[key].length);
  return {
    request_id: "00000000-0000-4000-8000-000000000000",
    policy: key === "new" ? "fallback:popular" : "linucb",
    model_versions: { retriever: null, ranker: null, bandit_policy: null },
    items: LISTS[key].slice(0, k).map((row, i) => {
      const id = `${key}-${i}`;
      return {
        product_id: id,
        rank: i + 1,
        score: 1 - i / 10,
        propensity: 1,
        is_exploration: EXPLORING.has(id),
        product: product(id, row),
      };
    }),
  };
}

function trending(k) {
  return {
    items: TRENDING.slice(0, k).map((row, i) => ({
      units: 900 - i * 70,
      product: product(`trend-${i}`, row),
    })),
  };
}

// Every product in the lists, by id, with a colour for the product page.
const COLOURS = ["Black", "Beige", "Light Blue", "Grey", "Dark Green", "White"];
const PRODUCTS = new Map();
for (const [key, rows] of Object.entries(LISTS)) {
  rows.forEach((row, i) => PRODUCTS.set(`${key}-${i}`, row));
}
TRENDING.forEach((row, i) => PRODUCTS.set(`trend-${i}`, row));

function productPage(id) {
  const row = PRODUCTS.get(id);
  if (!row) return null;
  const n = [...PRODUCTS.keys()].indexOf(id);
  return {
    ...product(id, row),
    colour: COLOURS[n % COLOURS.length],
    created_at: "2020-06-01T00:00:00Z",
  };
}

// "Similar items": the other products of the same type, then the rest.
function similar(id, k) {
  const [, category] = PRODUCTS.get(id);
  const others = [...PRODUCTS.entries()].filter(
    ([otherId, row]) => otherId !== id && row[0] !== PRODUCTS.get(id)[0],
  );
  const seen = new Set();
  const ranked = [
    ...others.filter(([, row]) => row[1] === category),
    ...others.filter(([, row]) => row[1] !== category),
  ].filter(([, row]) => !seen.has(row[0]) && seen.add(row[0]));
  return {
    product_id: id,
    items: ranked.slice(0, k).map(([otherId, row], i) => ({
      score: 0.9 - i * 0.05,
      product: product(otherId, row),
    })),
  };
}

// The admin catalogue: 43 products, the newest first, one a day back from
// 12 Sep 2020. Names repeat with a number so every row is different.
const CATALOGUE_NAMES = [
  ["Relaxed cotton tee", UPPER, "Off White"],
  ["Ribbed knit cardigan", UPPER, "Black"],
  ["Wide-leg trousers", LOWER, "Beige"],
  ["Linen-blend shirt", UPPER, "Light Blue"],
  ["Satin slip dress", FULL, "Black"],
  ["Canvas tote bag", "Bags", "Natural"],
  ["Chunky trainers", "Shoes", "White"],
];
const CATALOGUE = Array.from({ length: 43 }, (_, i) => {
  const [name, category, colour] = CATALOGUE_NAMES[i % CATALOGUE_NAMES.length];
  return {
    id: String(706016001 + i * 13297).padStart(10, "0"),
    name: `${name} ${Math.floor(i / CATALOGUE_NAMES.length) + 1}`,
    category,
    price: 9.99 + (i % 9) * 5,
    image_url: null,
    colour,
    created_at: new Date(Date.UTC(2020, 8, 12 - i)).toISOString(),
  };
});

function listProducts(params) {
  const page = Number(params.get("page") ?? 1);
  const pageSize = Number(params.get("page_size") ?? 24);
  const category = params.get("category");
  const words = (params.get("q") ?? "")
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  const matches = CATALOGUE.filter(
    (p) =>
      (!category || p.category === category) &&
      words.every((w) =>
        p.name
          .toLowerCase()
          .split(/[^a-z0-9]+/)
          .some((n) => n.startsWith(w)),
      ),
  );
  return {
    items: matches.slice((page - 1) * pageSize, page * pageSize),
    page,
    page_size: pageSize,
    total: matches.length,
  };
}

const WINDOW_SLOTS = { "1h": [300, 12], "24h": [3600, 24], "30d": [86400, 30] };

// Two policies over the window: the bandit with most of the traffic and a
// gently wavy CTR around 3.4%, and the best-seller fallback with a little.
function kpis(window) {
  const [bucketSeconds, slots] = WINDOW_SLOTS[window];
  const now = Math.floor(Date.now() / 1000) * 1000;
  const first = now - bucketSeconds * slots * 1000;
  const series = [];
  const totals = {};
  for (let i = 0; i < slots; i++) {
    const start = new Date(first + i * bucketSeconds * 1000).toISOString();
    for (const [policy, impressions, base] of [
      ["linucb:v2", 400 + ((i * 37) % 60), 0.034],
      ["fallback:popular", 30 + ((i * 11) % 9), 0.021],
    ]) {
      const ctr = base + 0.004 * Math.sin(i / 2.5);
      const clicks = Math.round(impressions * ctr);
      series.push({
        start,
        policy,
        impressions,
        clicks,
        ctr: clicks / impressions,
      });
      totals[policy] ??= { policy, impressions: 0, clicks: 0, ctr: null };
      totals[policy].impressions += impressions;
      totals[policy].clicks += clicks;
    }
  }
  const byPolicy = Object.values(totals)
    .sort((a, b) => a.policy.localeCompare(b.policy))
    .map((t) => ({ ...t, ctr: t.clicks / t.impressions }));
  return {
    window,
    generated_at: new Date(now).toISOString(),
    ctr_by_policy: byPolicy,
    exploration_share: 0.0962,
    coverage: 0.1823,
    latency_p95_ms: 43.6,
    bucket_seconds: bucketSeconds,
    ctr_series: series,
  };
}

function send(res, status, data) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(data));
}

const DELAYS = { "test-slow": 700, "test-hang": 5000 };

const EVENTS = [];

createServer((req, res) => {
  let raw = "";
  req.on("data", (chunk) => (raw += chunk));
  req.on("end", () => {
    const url = new URL(req.url ?? "/", "http://localhost");
    if (req.method === "GET" && url.pathname === "/v1/customers/demo") {
      return send(res, 200, { customers: CUSTOMERS });
    }
    if (req.method === "GET" && url.pathname === "/v1/products") {
      if (url.searchParams.get("q") === "down") {
        return send(res, 503, { detail: "MySQL is unavailable." });
      }
      return send(res, 200, listProducts(url.searchParams));
    }
    if (req.method === "GET" && url.pathname === "/v1/products/trending") {
      return send(res, 200, trending(Number(url.searchParams.get("k")) || 12));
    }
    if (req.method === "POST" && url.pathname === "/v1/events") {
      EVENTS.push(...JSON.parse(raw || "{}").events);
      res.writeHead(202);
      return res.end();
    }
    if (req.method === "GET" && url.pathname === "/test/events") {
      return send(res, 200, { events: EVENTS });
    }
    if (req.method === "POST" && url.pathname === "/v1/recommend") {
      const body = JSON.parse(raw || "{}");
      if (body.customer_id === "test-down") {
        return send(res, 500, { detail: "Internal Server Error" });
      }
      const delay = DELAYS[body.customer_id] ?? 0;
      return setTimeout(() => send(res, 200, recommend(body)), delay);
    }
    const match = url.pathname.match(/^\/v1\/products\/([^/]+)(\/similar)?$/);
    if (req.method === "GET" && match) {
      const [, id, isSimilar] = match;
      if (!PRODUCTS.has(id)) {
        return send(res, 404, { detail: `No product with id ${id}.` });
      }
      if (!isSimilar) return send(res, 200, productPage(id));
      if (id === "demo-0002-5")
        return send(res, 200, { product_id: id, items: [] });
      if (id === "demo-0002-4") {
        return send(res, 500, { detail: "Internal Server Error" });
      }
      return send(
        res,
        200,
        similar(id, Number(url.searchParams.get("k")) || 8),
      );
    }
    if (req.method === "GET" && url.pathname === "/v1/admin/kpis") {
      const window = url.searchParams.get("window") ?? "24h";
      if (window === "7d") {
        return send(res, 503, { detail: "The KPIs are still being counted." });
      }
      return send(res, 200, kpis(window));
    }
    if (req.method === "GET" && url.pathname === "/v1/admin/experiments") {
      return send(res, 200, { experiments: EXPERIMENTS });
    }
    if (req.method === "GET" && url.pathname === "/v1/admin/models") {
      return send(res, 200, { models: MODELS });
    }
    if (req.method === "POST" && url.pathname === "/test/promote") {
      const change = JSON.parse(raw || "{}");
      const model = MODELS.find((m) => m.name === change.name);
      if (!model) return send(res, 404, { detail: "No such model" });
      Object.assign(model, change);
      return send(res, 200, model);
    }
    if (url.pathname === "/ready") {
      return send(res, 200, {
        ready: true,
        checks: { models: true, redis: true, mysql: true },
        serving_mode: "normal",
      });
    }
    if (url.pathname === "/health") return send(res, 200, { status: "ok" });
    send(res, 404, { detail: "Not found" });
  });
}).listen(PORT, () => console.log(`fake API on http://localhost:${PORT}`));
