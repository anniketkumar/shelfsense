# Database upkeep: retention, backups and slow queries

MySQL keeps the online side of ShelfSense: the catalogue, the customers and the two logs the
API writes, `impressions` (one row per product shown) and `events` (one row per click or
add-to-cart). This page covers the three jobs that keep it healthy:

| Job | Command | What it does |
| --- | --- | --- |
| Retention | `make db-retention` | moves log rows older than 90 days out of MySQL into Parquet files |
| Backup | `make db-backup` | dumps the whole database to `data/backups/shelfsense-<time>.sql.gz` |
| Restore | `make db-restore BACKUP=<file> YES=1` | loads a backup back into MySQL |
| Slow queries | `make slow-queries` | lists the slowest kinds of query from MySQL's slow-query log |

All of them use `$SHELFSENSE_DATABASE_URL`, like the other database commands (default: the
MySQL container of `make db-up`).

## 1. Retention: keep 90 days of logs in MySQL

Without it, `impressions` grows by 12 rows for every list the API serves, forever. Bigger
tables mean bigger backups, slower restores and slower admin queries.

```bash
make db-retention RETENTION_ARGS=--dry-run   # only count what would move
make db-retention                            # move it
```

What happens, for `impressions` and then `events`, a chunk of 10,000 rows at a time:

1. Read the oldest rows whose `ts` is before the cutoff (now minus `keep_days`).
2. Write them to `data/logs/archive/<table>/part-<first id>-<last id>.parquet`.
3. Delete exactly those rows from MySQL, and check that the number deleted matches.

A row is only deleted after its file is on disk. If the job is stopped half-way, running it
again picks up where it left off and nothing is lost or counted twice. The archive files have
the same columns as `make export-logs`, so OPE can still use old months:
`shelfsense.db.retention.read_archive("data/logs/archive", "impressions")`.

Settings are in `configs/db.yaml` under `retention:`. `keep_days: 90` is a guess: the admin
console looks back at most 30 days, and 90 leaves room for a few months of OPE straight from
MySQL. `--keep-days N` on the command line overrides it for one run.

How often: once a week is enough (each run only moves what is older than the cutoff). This
repository does not schedule it; on a server, a weekly cron job running `make db-retention`
would do. That cron line has not been tried here.

## 2. Backups and restores

```bash
make db-backup                                                      # new backup, keeps the newest 7
make db-restore BACKUP=data/backups/shelfsense-20261221T113745Z.sql.gz YES=1
```

A backup is the output of MySQL's own `mysqldump`: plain SQL that rebuilds every table,
including `alembic_version`, so the restored database knows which migrations it has. Details:

- **Consistent while the API is running.** `--single-transaction` reads every table as it was
  at one moment, without locking them.
- **Checked before it counts.** `mysqldump` must finish without an error and the file must end
  with the `-- Dump completed` line. Until then it is a `.partial` file, which is deleted if
  anything fails.
- **No password on the command line.** It is passed in the `MYSQL_PWD` environment variable,
  so other programs on the computer can't read it from the process list.
- **Runs inside the MySQL container.** By default the Makefile runs `mysqldump` and `mysql` in
  the `make db-up` container, so nothing extra needs installing (Windows included). If you have
  the MySQL client tools on your computer, `DB_CLIENT=` (empty) uses those instead.
- **Rotation.** Only the newest `BACKUP_KEEP` backups (default 7) are kept.

A restore **replaces** every table that is in the backup, which is why it needs `YES=1`. The
target database must already exist.

A backup on the same disk as the database does not help if that disk dies. Copy
`data/backups/` somewhere else (another disk or a cloud bucket). This is advice, not something
the repository does for you.

### Restore test

The round trip runs in CI on every pull request (`tests/db/test_backup.py`): seed the made-up
sample, back it up, restore it into a second, empty database, and compare every table's row
count and `CHECKSUM TABLE`. A restore over changed rows puts the old rows back.

It was also tested once at a larger size, on 2026-12-21, against MySQL 8.4 in Docker on a
cloud machine, with **made-up** data (2,252,632 impressions, 87,967 events, 105,542 products,
50,000 customers):

| Step | Result |
| --- | --- |
| `make db-backup` (inside the container) | 15 s, 57 MB file |
| `make db-restore` into an empty database | 2 min 26 s |
| Row counts + `CHECKSUM TABLE`, all 7 tables | identical |

## 3. Slow-query log

The MySQL container now writes every query that takes longer than **0.2 s** to
`/var/lib/mysql/slow.log` (settings in `docker/docker-compose.yml`). `make slow-queries`
groups the entries by kind of query (the same query with other values counts as one kind)
and lists the slowest first:

```text
1. ran 4x, total 2.40 s, mean 0.601 s, max 1.924 s, 237,075 rows examined per row sent
   SELECT count(DISTINCT impressions.product_id) AS count_1 FROM impressions WHERE ...
```

"Rows examined per row sent" is the number to look at: a big number for a query that returns
few rows usually means MySQL read far more than it needed, often because an index is missing.
Then run the query with `EXPLAIN` in front to see which index MySQL picked.

0.2 s is a guess: every query on a storefront request measured below 0.15 s (table below),
so anything slower than 0.2 s is worth a look. Change `--long-query-time` in the compose file
to log more or less.

### Review, 2026-12-21

**Setup.** MySQL 8.4 in Docker, migrated to the latest schema, filled with **made-up** rows:
105,542 products, 50,000 customers, 3,000,000 impressions over 120 days (about 1 list every
40 s) and 117,342 events. For the review the threshold was set to 0 s, so every query was
logged; then every database query the app runs was run once. The numbers come from one run on
a shared cloud machine, so treat them as rough sizes, not exact speeds.

| Query (where it runs) | Time |
| --- | --- |
| One product by id (product page) | 0.002 s |
| Demo customers (customer switcher) | 0.004 s |
| Catalogue page 1, all products / one category | 0.013 s / 0.012 s |
| Catalogue page 100 | 0.08 s |
| Catalogue search "dress" (FULLTEXT) | 0.14 s |
| Log writer: insert 1,000 impressions | 0.04 s |
| Admin KPIs, last 1 h / 24 h | 0.08 s / 0.16 s |
| Admin KPIs, last 7 days / 30 days | **1.2 s / 5.2 s** |
| `make export-logs`, all 3 million rows | 39 s (0.5 s per 200,000-row chunk) |
| `make db-retention --dry-run` | 1.4 s |
| `make db-retention`, 748,368 impressions + 29,375 events older than 90 days | 1 min 30 s |

**Findings.**

1. **Admin KPIs for 7 and 30 days are the only app queries over 0.2 s.** They count every
   impression in the window, through the covering index from migration 0003 (`EXPLAIN` shows
   no table reads). The work grows with the traffic in the window, not with the size of the
   table. This was already known: the admin route keeps the last answer and refreshes it in
   the background (`serving/admin.py`), so no page waits for it. No change. These queries
   will show up in the slow log on every refresh; that is expected.
2. **Each retention delete takes about 1 s per 10,000 rows**, because every deleted row is also
   removed from the 6 other indexes on `impressions` (besides the primary key). The delete only touches old rows at the low end
   of the table, while the API inserts new rows at the high end, so it should not block the API.
   That last part is reasoned from how MySQL locks rows, not measured under load. If request
   times go up while the job runs, lower `retention.chunk_rows`.
3. **The retention job's `events` query sorts all old events on each chunk.** `events` has no
   index that starts with `ts`, so MySQL uses `(type, ts)` with a "skip scan" and then sorts
   (`Using filesort` in `EXPLAIN`). With 29,375 old events that took 0.02 to 0.05 s per chunk.
   It would grow with millions of old events; an index on `events (ts)` would fix it but costs
   a little on every insert, so it is not added now. The `impressions` query reads the
   primary key in order and stops after 10,000 rows (no sort).
4. **Catalogue search is the slowest storefront query (0.14 s)**, reading about 900 rows per
   row returned from the FULLTEXT index. Under the threshold, no change.
5. **Nothing else came close.** Every other query took under 0.1 s and used an index.
