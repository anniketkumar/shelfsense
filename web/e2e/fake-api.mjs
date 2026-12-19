// A tiny stand-in for the ShelfSense API, used only by the browser tests in e2e/.
// It answers the two routes the home page calls, with a different list of
// products for each demo customer, so a test can see the list change.
// Run: node e2e/fake-api.mjs (port from FAKE_API_PORT, default 8765).
import { createServer } from "node:http";

const PORT = Number(process.env.FAKE_API_PORT) || 8765;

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

// Product names per customer; "new" is the cold-start list for a new visitor.
const LISTS = {
  new: ["Relaxed cotton tee", "Straight jeans", "Oversized hoodie"],
  "demo-0001": ["Ribbed knit cardigan", "Fine-knit jumper", "Wool scarf"],
  "demo-0002": ["Wide-leg trousers", "Chino trousers", "Leather belt"],
};

function recommend(body) {
  const key = body.customer_id in LISTS ? body.customer_id : "new";
  const k = Math.min(body.k ?? 12, LISTS[key].length);
  return {
    request_id: "00000000-0000-4000-8000-000000000000",
    policy: key === "new" ? "fallback:popular" : "linucb",
    model_versions: { retriever: null, ranker: null, bandit_policy: null },
    items: LISTS[key].slice(0, k).map((name, i) => ({
      product_id: `${key}-${i}`,
      rank: i + 1,
      score: 1 - i / 10,
      propensity: 1,
      is_exploration: false,
      product: {
        id: `${key}-${i}`,
        name,
        category: "Garment Upper body",
        price: 19.99,
        image_url: null,
      },
    })),
  };
}

function send(res, status, data) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(data));
}

createServer((req, res) => {
  let raw = "";
  req.on("data", (chunk) => (raw += chunk));
  req.on("end", () => {
    if (req.method === "GET" && req.url === "/v1/customers/demo") {
      return send(res, 200, { customers: CUSTOMERS });
    }
    if (req.method === "POST" && req.url === "/v1/recommend") {
      return send(res, 200, recommend(JSON.parse(raw || "{}")));
    }
    if (req.url === "/health") return send(res, 200, { status: "ok" });
    send(res, 404, { detail: "Not found" });
  });
}).listen(PORT, () => console.log(`fake API on http://localhost:${PORT}`));
