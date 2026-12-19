# Public demo: how it is deployed

The public demo is the storefront and admin console that anyone can open in a browser.
It costs nothing to run: every piece is on a free plan.

```
visitor's browser
   │  https://<your-app>.vercel.app
   ▼
Web app (Next.js) on Vercel, free Hobby plan
   │  https://<server-ip-with-dashes>.sslip.io, with the API key (the browser never sees it)
   ▼
One free Oracle Cloud server (ARM, 2 CPU cores, 12 GB memory), running docker/demo/compose.yml:
   Caddy (HTTPS) ──► API (FastAPI + the demo models) ──► MySQL 8.4
                                                     └──► Redis
```

## What is different from the real system

- **Made-up shop, not H&M.** The H&M competition rules don't allow publishing their data,
  or models trained on it ([`data_licences.md`](data_licences.md)). So the demo runs on an
  invented shop: 1,500 products, 4,000 customers and about 43,000 purchases over 16 weeks,
  written by `shelfsense demo-world` ([`configs/demo.yaml`](../configs/demo.yaml)). The
  products have plain names like "Relaxed linen shirt", no photos (a placeholder is shown),
  and prices chosen by the generator.
- **Small models trained on that shop.** The demo image runs the normal pipeline on it
  (`data`, `features`, `train-retriever`, `build-index`, `ranker-dataset`, `train-ranker`,
  `calibrate-ranker`, `bandit-replay`) with the smaller settings in `configs/demo/`, then
  moves `@production` with the same eval gate as a real release. This takes about one
  minute and the result is about 8 MB. The numbers these models score are about the
  made-up shop only; the real results are in [`eval_report.md`](eval_report.md).
- **MySQL and Redis run on the same server as the API**, not on a managed database
  service. MySQL keeps its rows in a Docker volume. Redis keeps nothing: the API reloads
  it every time it starts.
- **No MLflow server and no Grafana.** The models are read from a registry file inside the
  image. The admin console's "View in MLflow" links therefore don't open anything.

## Waiting times

- **The server never sleeps** (unlike most free plans), so there is no cold-start wait
  for a normal visit.
- **After the server restarts** (an update, or Oracle restarting the machine), the API
  needs a few minutes before it answers: MySQL starts, the tables and the catalogue are
  loaded, then the models. Until then the storefront shows its "couldn't load" states.
- The web app runs on Vercel's serverless functions; the first visit after a quiet
  period may take a second or two longer (a guess, not measured).

## The free plans (checked 2026-12-19, check again before relying on them)

| Service | What the free plan gives | Limits that matter here |
|---|---|---|
| Oracle Cloud Always Free | Ampere A1 (ARM) servers: 2 CPU cores and 12 GB memory in total | A card and a phone number to sign up (identity check, not charged unless you upgrade); servers only in your home region |
| Vercel Hobby | Next.js hosting, 100 GB data transfer and 4 hours of active CPU a month | Personal, non-commercial use only |
| sslip.io | A free name for any IP address (1-2-3-4.sslip.io → 1.2.3.4) | None for this use |

Why not the usual free hosts? Render and Koyeb give 512 MB of memory, and just loading
the API's libraries (PyTorch, FAISS, LightGBM, MLflow) takes about 565 MB. Hugging Face
now asks for a paid plan to create Docker apps (forum reports, no official notice).

## Setting it up

One action per step. Part 1 makes the server, part 2 the web app, part 3 connects them.

### Part 1: the API server on Oracle Cloud

1. Go to <https://www.oracle.com/cloud/free/> and click **Start for free**.
2. Sign up. Pick the **home region** closest to you (for Singapore: *Singapore*). It can't
   be changed later, and free servers only run there.
3. Sign in to the Oracle Cloud console.
4. Open the menu (☰) → **Compute** → **Instances**, then click **Create instance**.
5. Name it `shelfsense-demo`.
6. Under **Image and shape**, click **Edit**, then **Change image**, pick **Ubuntu**,
   version **24.04** (not "Minimal"), and click **Select image**.
7. Click **Change shape**, pick **Ampere**, then **VM.Standard.A1.Flex**, set **2 OCPUs**
   and **12 GB memory**, and click **Select shape**. It should say "Always Free-eligible".
8. Under **Add SSH keys**, choose **Generate a key pair for me** and click **Save private
   key**. Keep the file (for example in `C:\Users\<you>\.ssh\shelfsense-demo.key`).
9. Click **Create**. Wait until the state says **Running**.
10. Copy the **Public IP address** from the instance page (for example `140.245.1.2`).
11. On the same page, click the **Subnet** link, then the **Default Security List**, then
    **Add Ingress Rules**.
12. Add a rule: Source CIDR `0.0.0.0/0`, destination port range `80,443`. Click
    **Add Ingress Rules**.
13. On your PC, open **PowerShell**.
14. Connect to the server (use your key path and IP):
    ```powershell
    ssh -i C:\Users\<you>\.ssh\shelfsense-demo.key ubuntu@140.245.1.2
    ```
    Type `yes` when it asks about the fingerprint. The prompt changes to `ubuntu@shelfsense-demo`.
15. Install Docker (Docker's official install script):
    ```bash
    curl -fsSL https://get.docker.com | sudo sh
    ```
16. Let your user run Docker, then log out:
    ```bash
    sudo usermod -aG docker ubuntu && exit
    ```
17. Connect again with the same `ssh` command as step 14.
18. Let web traffic through the server's own firewall (Oracle's Ubuntu image blocks it):
    ```bash
    sudo iptables -I INPUT 6 -p tcp -m multiport --dports 80,443 -j ACCEPT
    sudo netfilter-persistent save
    ```
19. Download the code:
    ```bash
    git clone https://github.com/anniketkumar/shelfsense.git && cd shelfsense
    ```
20. Make the settings file:
    ```bash
    cp docker/demo/.env.example docker/demo/.env
    ```
21. Make four random passwords and write them down (run it four times):
    ```bash
    openssl rand -hex 24
    ```
22. Open the settings file:
    ```bash
    nano docker/demo/.env
    ```
23. Fill it in: `DEMO_DOMAIN` = your IP with dashes plus `.sslip.io` (for
    `140.245.1.2`: `140-245-1-2.sslip.io`), and one password from step 21 for each of
    `MYSQL_PASSWORD`, `MYSQL_ROOT_PASSWORD`, `SHELFSENSE_API_KEY`, `SHELFSENSE_ADMIN_KEY`.
    Leave `SHELFSENSE_ALLOWED_ORIGINS` empty for now. Save with **Ctrl+O**, **Enter**,
    then **Ctrl+X**.
24. Build and start everything (the first time takes about 10 to 15 minutes, a guess):
    ```bash
    sh docker/demo/deploy.sh
    ```
25. Check it: open `https://140-245-1-2.sslip.io/ready` in your browser (your own
    address). It should show `"ready": true`, `"models": true`, `"redis": true`,
    `"mysql": true` and `"serving_mode": "normal"`.

### Part 2: the web app on Vercel

1. Go to <https://vercel.com/signup> and sign up with **Continue with GitHub**.
2. Click **Add New…** → **Project**.
3. Find `shelfsense` in the list and click **Import** (allow Vercel to see the repository
   if it asks).
4. Next to **Root Directory**, click **Edit**, choose `web`, and click **Continue**.
5. Open **Environment Variables** and add these four:

   | Name | Value |
   |---|---|
   | `SHELFSENSE_API_URL` | `https://140-245-1-2.sslip.io` (your address from part 1) |
   | `SHELFSENSE_API_KEY` | the same value as in `docker/demo/.env` |
   | `SHELFSENSE_ADMIN_KEY` | the same value as in `docker/demo/.env` |
   | `SHELFSENSE_ADMIN_PASSWORD` | `shelfsense-demo` (the README shows it: the admin console can only look) |

6. Click **Deploy** and wait for "Congratulations".
7. Copy the address Vercel gives the project (for example
   `https://shelfsense.vercel.app`).

### Part 3: connect them

1. On the server (`ssh` as in part 1, step 14), go to the code:
   ```bash
   cd shelfsense
   ```
2. Open `docker/demo/.env` with `nano` again and set `SHELFSENSE_ALLOWED_ORIGINS` to the
   Vercel address from part 2, step 7. Save and exit.
3. Restart the API with the new setting:
   ```bash
   sh docker/demo/deploy.sh
   ```
4. Open the Vercel address. The home page should show "Recommended for you" after you
   pick a customer in the header.

## Looking after it

- **Update to the newest code:** `cd shelfsense && git pull && sh docker/demo/deploy.sh`
  on the server. Vercel updates the web app by itself when `develop` (the repository's
  default branch) changes. Both follow `develop`, so the two halves always match.
- **See the API's log:** `docker compose -f docker/demo/compose.yml --env-file docker/demo/.env logs -f api`
- **Restart everything:** `docker compose -f docker/demo/compose.yml --env-file docker/demo/.env restart`
- **Start from an empty database** (removes the demo's clicks and impressions):
  `docker compose -f docker/demo/compose.yml --env-file docker/demo/.env down -v`, then
  `sh docker/demo/deploy.sh`.
- The CI job `demo-image` builds the demo image and starts this exact setup on an ARM
  machine for every pull request, so a change that breaks the demo fails there first.
