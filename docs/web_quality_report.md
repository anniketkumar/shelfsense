# Web app quality report: accessibility and Lighthouse

This report checks the Next.js web app (storefront and admin console) against
the PRD goals: **Lighthouse performance ≥ 85 and accessibility ≥ 90 on the
home page**, and a site that people using a keyboard or a screen reader can use.

## Result

| Goal (home page) | Target | Mobile | Desktop |
| --- | --- | --- | --- |
| Lighthouse performance | ≥ 85 | **98** (94–100) | **100** (100–100) |
| Lighthouse accessibility | ≥ 90 | **100** (100–100) | **100** (100–100) |

Both goals are met. Each number is the mean of 3 Lighthouse runs, with the
lowest and highest run in brackets.

## How it was measured

- **Build**: the production build (`npm run build`), started the same way as
  the Docker image (`node e2e/start-web.mjs`, standalone server).
- **Data**: the browser tests' fake API (`e2e/fake-api.mjs`) instead of the real
  Python API, so the numbers measure the web app only, not model latency. The
  real API answered `/v1/recommend` with p95 44 ms in the load test
  ([load_test_report.md](load_test_report.md)), so it should not change the
  picture much (a guess, not measured together).
- **Tool**: Lighthouse 13.9.1 in headless Chromium, on localhost, 3 runs per
  page. "Mobile" is Lighthouse's default (a mid-range phone with a slow 4G
  connection, simulated). "Desktop" is `--preset=desktop`.
- **Pages**: home, product page, cart (with no items) and admin login. The other
  admin pages need a logged-in session, so they were checked with axe (below)
  but not with Lighthouse.

To repeat a run:

```bash
cd web
npm run build
node e2e/fake-api.mjs &                     # fake API on port 8765
PORT=3100 SHELFSENSE_API_URL=http://localhost:8765 node e2e/start-web.mjs &
npx lighthouse http://localhost:3100/ --only-categories=performance,accessibility,best-practices,seo --view
```

## All pages (mean of 3 runs, lowest–highest in brackets)

| Page | Screen | Performance | Accessibility | Best practices | SEO |
| --- | --- | --- | --- | --- | --- |
| Home | Mobile | 98 (94–100) | 100 | 96 | 100 |
| Product | Mobile | 97 (95–99) | 100 | 96 | 100 |
| Cart | Mobile | 89 (89–90) | 100 | 96 | 100 |
| Admin login | Mobile | 99 (98–100) | 100 | 100 | 100 |
| Home | Desktop | 100 | 100 | 96 | 100 |
| Product | Desktop | 100 | 100 | 96 | 100 |
| Cart | Desktop | 100 | 100 | 96 | 100 |
| Admin login | Desktop | 100 | 100 | 100 | 100 |

Page speed details for the home page on mobile: first content after 0.77 s,
largest content after 1.35 s (0.76–2.53 s), total blocking time 123 ms, layout
shift 0.000.

Known gaps (not fixed here, outside the issue's scope):

- **Cart on mobile is 89**, lower than the other pages. The cart is kept in the
  browser (localStorage), so the page first draws an empty state and then the
  real cart, which moves things on screen (layout shift 0.145). It is still
  above 85.
- **Best practices is 96, not 100**, on the store pages. The header links
  Women/Men/Kids/Sport and the search box go to `/search`, which does not exist
  yet, so the browser logs a 404 when it prefetches them. They now land on the
  store's own 404 page (below) instead of a bare error page.

## Accessibility pass

### Automatic check (axe)

`web/e2e/accessibility.spec.ts` runs [axe-core](https://github.com/dequelabs/axe-core)
(WCAG 2.2 A and AA rules) on every page, on a desktop (1280 px) and a phone
(390 px) screen, as part of the Playwright suite in CI:

- store: home (new visitor, demo customer, API down), product page, product not
  found, unknown page, empty cart, cart with an item
- admin: login, overview, catalogue, experiments, models

Before this pass axe found these problems. All are fixed, and the test fails if
any comes back.

| Problem | Where | Fix |
| --- | --- | --- |
| Grey text too light (contrast 2.8–4.4, needs 4.5) | footer, hero subtitles, admin labels, table headers, chart axis | Secondary text `#6b6b6b` → `#5f5f5f`; light grey `#8a8a8a`/`#9a9a9a` → new `faint` colour `#6f6f6f` |
| White text on terracotta 4.47 (needs 4.5) | "Exploring" tag | Terracotta `#c0583b` → `#b65236` (slightly darker, same hue) |
| Button's spoken name didn't match its visible text | customer switcher | Name is now its own text, "Shopping as Mei Lin"; "Change demo customer" is read as a hint |
| Link's spoken name didn't match its visible text | "View in MLflow" links | Visible text kept; model name added as screen-reader-only text |
| Image link with no name | cart rows | Hidden from screen readers (the product name next to it is the same link) |
| Sideways-scrolling table can't be reached by keyboard | admin tables on a phone | Table box can now get keyboard focus, so arrow keys scroll it |

### Checked by hand

axe can't judge everything, so these were checked by pressing Tab through the
home page (desktop) and the cart page (phone):

- **Focus order** follows the page: logo, sections, search, customer switcher,
  cart, then the page content from top to bottom.
- **Focus is visible** on every stop. The search box had no focus ring (its
  outline was turned off); it now shows a navy ring.
- **Alt text**: product pictures are drawings, not photos, and each product card
  is a link named by the product name, so the drawing is decorative.

## Error and empty states

- New store error page (`app/error.tsx`): if a page crashes while drawing, the
  shopper sees "Something went wrong" with **Try again** and **Back to the
  store**, inside the normal header and footer.
- New admin error page: the same box inside the admin sidebar, leading back to
  the overview.
- New last-resort page (`app/global-error.tsx`) for when the whole layout fails.
- New site-wide 404 page (`app/not-found.tsx`) for any unknown address, in the
  same style as the existing "product not found" page.
- Empty states that already existed and were checked: empty cart, no similar
  items, no catalogue matches, API down on home and admin pages.
