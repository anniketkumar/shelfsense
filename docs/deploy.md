# Public demo: how it is deployed

The public demo is the storefront and admin console that anyone can open in a browser.
It runs on free plans and costs nothing while nobody is using it.

```
visitor's browser
   │  https://<your-app>.vercel.app
   ▼
Web app (Next.js) on Vercel, free Hobby plan
   │  https://shelfsense-demo-….run.app, with the API key (the browser never sees it)
   ▼
One Google Cloud Run service (docker/demo/cloudrun/service.yaml), three containers on one machine:
   api (FastAPI + the demo models) ──► mysql (MySQL 8.4)
                                   └──► redis
```

## What is different from the real system

- **Made-up shop, not H&M.** The H&M competition rules don't allow publishing their data,
  or models trained on it ([`data_licences.md`](data_licences.md)). So the demo runs on an
  invented shop: 1,500 products, 4,000 customers and about 43,000 purchases over 16 weeks,
  written by `shelfsense demo-world` ([`configs/demo.yaml`](../configs/demo.yaml)). The
  products have plain names like "Relaxed linen shirt", no photos (a placeholder is shown),
  and prices chosen by the generator.
- **Small models trained on that shop.** The demo image (`docker/Dockerfile.demo`) runs
  the normal pipeline on it (`data`, `features`, `train-retriever`, `build-index`,
  `ranker-dataset`, `train-ranker`, `calibrate-ranker`, `bandit-replay`) with the smaller
  settings in `configs/demo/`, then moves `@production` with the same eval gate as a real
  release. This takes about one minute and the result is about 8 MB. The numbers these
  models score are about the made-up shop only; the real results are in
  [`eval_report.md`](eval_report.md).
- **MySQL and Redis run next to the API, in memory.** They are two extra containers in
  the same Cloud Run service, not managed databases. When Cloud Run stops the machine
  after a quiet spell, their contents are gone; the next start loads the catalogue and
  customers again. So clicks, impressions and the admin console's numbers start from zero
  after every quiet spell, and the bandit forgets what it learnt.
- **No MLflow server and no Grafana.** The models are read from a registry file inside the
  image. The admin console's "View in MLflow" links therefore don't open anything.

## Waiting times

- **First visit after a quiet spell: about a minute** (a guess until measured on the real
  service). Cloud Run starts the machine, MySQL starts empty, the tables, catalogue and
  Redis are filled, then the models load. Until then the storefront shows its "couldn't
  load" states; refreshing after a minute shows the recommendations.
- **After that, no wait** until the next quiet spell. Google doesn't promise how long a
  quiet spell must be before Cloud Run stops the machine.
- The web app runs on Vercel's serverless functions; its first visit after a quiet
  period may take a second or two longer (also a guess).

## The free plans (checked 2026-12-19, check again before relying on them)

| Service | What the free plan gives | Limits that matter here |
|---|---|---|
| Google Cloud Run | Each month: 180,000 vCPU-seconds, 360,000 GiB-seconds of memory and 2 million requests, counted only while a request is being handled (and while starting) | Needs a billing account with a card. The demo uses 3 vCPU and 3.5 GiB while active, so the free CPU covers about 16 hours of active time a month (our arithmetic) |
| GitHub Container Registry | Public images are free | The `shelfsense-demo`, `shelfsense-demo-mysql` and `shelfsense-demo-redis` packages must be public |
| Vercel Hobby | Next.js hosting, 100 GB data transfer and 4 hours of active CPU a month | Personal, non-commercial use only |

Why this setup? Render's and Koyeb's free plans give 512 MB of memory, and just loading the
API's libraries (PyTorch, FAISS, LightGBM, MLflow) takes about 565 MB. Hugging Face now
asks for a paid plan to create Docker apps (forum reports, no official notice). A free
server such as Oracle's Always Free ARM machine also fits (see "On your own server"
below), but its sign-up is strict about matching card, country and address. The free
managed MySQL-like database (TiDB) doesn't support the product search this API uses.

## Setting it up

One action per step. Nothing needs to be installed on your PC: the Google part runs in
Cloud Shell, a terminal inside your browser.

### Part 1: the demo image

The workflow **Demo image** (`.github/workflows/demo-image.yml`) builds the image and
publishes it as `ghcr.io/<owner>/shelfsense-demo` on every change to `develop`. It also
copies the official MySQL and Redis images to `ghcr.io/<owner>/shelfsense-demo-mysql` and
`shelfsense-demo-redis`, because Cloud Run doesn't accept a service that mixes images from
GHCR with images from Docker Hub.

1. Open the repository's **Actions** tab on GitHub.
2. Click **Demo image** on the left. If it has no green run yet, click **Run workflow**,
   keep `develop`, click **Run workflow**, and wait for the green tick (about 15 minutes).
3. Open your GitHub profile → **Packages**. For each of **shelfsense-demo**,
   **shelfsense-demo-mysql** and **shelfsense-demo-redis**: if it says **Private**, open
   **Package settings**, scroll to **Danger Zone**, click **Change visibility**, choose
   **Public** and confirm.

### Part 2: the API on Google Cloud Run

1. Open <https://console.cloud.google.com/> and sign in with your Google account.
2. Click the project list at the top, then **New project**. Name it `shelfsense-demo` and
   click **Create**. Make sure it is the selected project afterwards.
3. Open the menu (☰) → **Billing** and link the project to your billing account (the one
   with your card).
4. Still in **Billing**, open **Budgets & alerts** → **Create budget**. Set the amount to
   1 (in your currency) and keep the email alerts. This warns you if anything ever costs
   money.
5. Click the **Activate Cloud Shell** button (`>_`, top right). A terminal opens at the
   bottom of the page.
6. Download the code:
   ```bash
   git clone https://github.com/anniketkumar/shelfsense.git && cd shelfsense
   ```
7. Make the settings file:
   ```bash
   cp docker/demo/cloudrun/.env.example docker/demo/cloudrun/.env
   ```
8. Make four random passwords and write them down (run it four times):
   ```bash
   openssl rand -hex 24
   ```
9. Open the settings file in Cloud Shell's editor:
   ```bash
   cloudshell edit docker/demo/cloudrun/.env
   ```
10. Paste one password from step 8 after each of `MYSQL_PASSWORD=`,
    `MYSQL_ROOT_PASSWORD=`, `SHELFSENSE_API_KEY=` and `SHELFSENSE_ADMIN_KEY=`. Leave the
    other lines as they are. The editor saves by itself.
11. Back in the terminal, deploy:
    ```bash
    sh docker/demo/cloudrun/deploy.sh
    ```
    If it asks to enable an API or to pick a region, answer `y`. It ends by printing the
    demo API's address, like `https://shelfsense-demo-abc123-uc.a.run.app`.
12. Open that address followed by `/ready` in your browser. The first time takes about a
    minute. It should then show `"ready": true`, `"models": true`, `"redis": true`,
    `"mysql": true` and `"serving_mode": "normal"`.

### Part 3: the web app on Vercel

1. Go to <https://vercel.com/signup> and sign up with **Continue with GitHub**.
2. Click **Add New…** → **Project**.
3. Find `shelfsense` in the list and click **Import** (allow Vercel to see the repository
   if it asks).
4. Next to **Root Directory**, click **Edit**, choose `web`, and click **Continue**.
5. Open **Environment Variables** and add these four:

   | Name | Value |
   |---|---|
   | `SHELFSENSE_API_URL` | the address from part 2, step 11 |
   | `SHELFSENSE_API_KEY` | the same value as in `docker/demo/cloudrun/.env` |
   | `SHELFSENSE_ADMIN_KEY` | the same value as in `docker/demo/cloudrun/.env` |
   | `SHELFSENSE_ADMIN_PASSWORD` | `shelfsense-demo` (the README shows it: the admin console can only look) |

6. Click **Deploy** and wait for "Congratulations".
7. Click **Continue to Dashboard** and copy the address under **Domains** (for example
   `https://shelfsense.vercel.app`). This is the public demo link.

### Part 4: tell the API the web app's address

1. In Cloud Shell, open the settings file again (part 2, step 9) and set
   `SHELFSENSE_ALLOWED_ORIGINS=` to the Vercel address from part 3, step 7.
2. Deploy again:
   ```bash
   sh docker/demo/cloudrun/deploy.sh
   ```
3. Open the Vercel address. The home page should show "Recommended for you" after you
   pick a customer in the header (wait a minute and refresh if the API was asleep).

## Looking after it

- **Update to the newest code:** after a change lands on `develop`, wait for the **Demo
  image** workflow, then in Cloud Shell run
  `cd shelfsense && git pull && sh docker/demo/cloudrun/deploy.sh`. Vercel updates the web
  app by itself when `develop` (the repository's default branch) changes.
- **See the API's log:** Google Cloud console → **Cloud Run** → `shelfsense-demo` →
  **Logs**.
- **Cost:** the budget from part 2, step 4 emails you as soon as spending reaches it. At
  most one machine ever runs (`maxScale: "1"` in `service.yaml`).
- The CI job `demo-image` builds the demo image and starts the same containers with Docker
  Compose for every pull request, so a change that breaks the demo fails there first.

## On your own server

`docker/demo/compose.yml` runs the same demo on any Linux server with Docker, with Caddy
in front for HTTPS and MySQL rows kept in a Docker volume. Copy `docker/demo/.env.example`
to `docker/demo/.env`, fill it in (`DEMO_DOMAIN` can be a free `<ip-with-dashes>.sslip.io`
name), open ports 80 and 443, and run `sh docker/demo/deploy.sh` from the repository root.
