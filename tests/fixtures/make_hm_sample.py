"""Write the small, made-up H&M-style dataset in ``tests/fixtures/hm_sample/``.

Why made up? The H&M competition rules don't allow sharing their data (see
``docs/data_licences.md``), so CI can't use real rows. This script invents rows
with the same file names and column headers as the real Kaggle files, so the
whole pipeline (``shelfsense data``) can run end to end on every pull request.

The numbers are random but fixed by ``SEED``, so the files are identical every
time the script runs. ``tests/data/test_pipeline.py`` checks that the committed
CSVs still match this script.

On purpose, the sample also contains the awkward cases the real data has:

- article ids without their leading zero (spreadsheets drop it; ingest adds it back)
- ages written as ``"24.0"``, and missing ages / club statuses
- ``fashion_news_frequency`` spelled ``"None"`` (ingest turns it into ``"NONE"``)
- a customer row that appears twice (ingest drops the copy)
- the same purchase written on several identical rows (ingest counts them as ``quantity``)
- an article that is sold for the first time in the test week (cold-start article)

Run it from the repository root after changing it::

    uv run python tests/fixtures/make_hm_sample.py
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import random
from pathlib import Path
from typing import Final

SEED: Final = 14
OUT_DIR: Final = Path(__file__).resolve().parent / "hm_sample"

N_ARTICLES: Final = 60
N_CUSTOMERS: Final = 120
N_TRANSACTIONS: Final = 1_000
# 13 weeks that end on the real last day, so the default split config works:
# test 2020-09-16..22, val 09-09..15, train 06-24..09-08.
FIRST_DAY: Final = dt.date(2020, 6, 24)
LAST_DAY: Final = dt.date(2020, 9, 22)
TEST_START: Final = dt.date(2020, 9, 16)

# The real files have more columns than we use. Keeping them all checks that
# ingest still picks the right ones.
ARTICLE_COLUMNS: Final = [
    "article_id",
    "product_code",
    "prod_name",
    "product_type_no",
    "product_type_name",
    "product_group_name",
    "graphical_appearance_no",
    "graphical_appearance_name",
    "colour_group_code",
    "colour_group_name",
    "perceived_colour_value_id",
    "perceived_colour_value_name",
    "perceived_colour_master_id",
    "perceived_colour_master_name",
    "department_no",
    "department_name",
    "index_code",
    "index_name",
    "index_group_no",
    "index_group_name",
    "section_no",
    "section_name",
    "garment_group_no",
    "garment_group_name",
    "detail_desc",
]
CUSTOMER_COLUMNS: Final = [
    "customer_id",
    "FN",
    "Active",
    "club_member_status",
    "fashion_news_frequency",
    "age",
    "postal_code",
]
TRANSACTION_COLUMNS: Final = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]

# Invented product groups: (product_group_name, product types, garment_group_name).
GROUPS: Final = (
    ("Garment Upper body", ("T-shirt", "Sweater", "Blouse"), "Jersey"),
    ("Garment Lower body", ("Trousers", "Shorts", "Skirt"), "Trousers"),
    ("Accessories", ("Bag", "Hat", "Scarf"), "Accessories"),
    ("Shoes", ("Sneakers", "Boots"), "Shoes"),
)
COLOURS: Final = ("Black", "White", "Grey", "Blue", "Red", "Green")
SECTIONS: Final = ("Womens Basics", "Mens Basics", "Kids", "Sport")
CLUB_STATUSES: Final = ("ACTIVE", "ACTIVE", "ACTIVE", "PRE-CREATE", "LEFT CLUB", "")
NEWS_FREQUENCIES: Final = ("NONE", "NONE", "Regularly", "Monthly", "")


def _customer_id(i: int) -> str:
    """A 64-character lowercase hex id, like the real (hashed) ones."""
    return hashlib.sha256(f"shelfsense-sample-customer-{i}".encode()).hexdigest()


def _article_id(i: int) -> str:
    # Real ids start with a zero, e.g. 0108775015. Every third one is written
    # without it, the way a spreadsheet would save it.
    article_id = f"0{500_000_000 + i * 1_001:09d}"
    return article_id.lstrip("0") if i % 3 == 0 else article_id


def _articles(rng: random.Random) -> list[list[str]]:
    rows = []
    for i in range(N_ARTICLES):
        group, types, garment = GROUPS[i % len(GROUPS)]
        product_type = rng.choice(types)
        colour = rng.choice(COLOURS)
        row = {column: "0" for column in ARTICLE_COLUMNS}
        row.update(
            article_id=_article_id(i),
            product_code=f"0{500_000 + i:06d}",
            prod_name=f"Sample {product_type.lower()} {i}",
            product_type_name=product_type,
            product_group_name=group,
            graphical_appearance_name="Solid",
            colour_group_name=colour,
            perceived_colour_value_name="Medium",
            perceived_colour_master_name=colour,
            department_name="Sample",
            index_code="A",
            index_name="Sample",
            index_group_name="Sample",
            section_name=rng.choice(SECTIONS),
            garment_group_name=garment,
            detail_desc=f"Made-up test article {i}, not a real product",
        )
        rows.append([row[column] for column in ARTICLE_COLUMNS])
    return rows


def _customers(rng: random.Random) -> list[list[str]]:
    rows = []
    for i in range(N_CUSTOMERS):
        age = "" if i % 15 == 0 else f"{rng.randint(16, 80)}.0"
        news = "None" if i == 7 else rng.choice(NEWS_FREQUENCIES)
        fn_active = "1.0" if news in ("Regularly", "Monthly") else ""
        rows.append(
            [
                _customer_id(i),
                fn_active,
                fn_active,
                rng.choice(CLUB_STATUSES),
                news,
                age,
                f"postcode-{i % 25}",
            ]
        )
    rows.append(list(rows[3]))  # The same customer written twice.
    return rows


def _transactions(rng: random.Random) -> list[list[str]]:
    days = (LAST_DAY - FIRST_DAY).days + 1
    # The last article is "new": it is only sold in the test week.
    old_articles = [_article_id(i) for i in range(N_ARTICLES - 1)]
    new_article = _article_id(N_ARTICLES - 1)
    prices = {a: round(rng.uniform(0.005, 0.12), 6) for a in [*old_articles, new_article]}
    rows: list[list[str]] = []
    while len(rows) < N_TRANSACTIONS:
        day = FIRST_DAY + dt.timedelta(days=rng.randrange(days))
        if day >= TEST_START and rng.random() < 0.1:
            article = new_article
        else:
            # A few popular articles, a long tail of rare ones (like real shops).
            article = old_articles[min(int(rng.expovariate(0.12)), len(old_articles) - 1)]
        customer = _customer_id(min(int(rng.expovariate(0.03)), N_CUSTOMERS - 1))
        row = [day.isoformat(), customer, article, f"{prices[article]}", str(rng.choice((1, 2)))]
        # Sometimes the same item is bought 2 or 3 times: one identical row each.
        rows += [row] * (1 if rng.random() < 0.9 else rng.choice((2, 3)))
    rows = rows[:N_TRANSACTIONS]
    rows.sort(key=lambda r: r[0])  # The real file is sorted by date.
    return rows


def write_sample(out_dir: Path = OUT_DIR) -> list[Path]:
    """Write the three CSVs to ``out_dir`` and return their paths."""
    rng = random.Random(SEED)
    files = {
        "articles.csv": (ARTICLE_COLUMNS, _articles(rng)),
        "customers.csv": (CUSTOMER_COLUMNS, _customers(rng)),
        "transactions_train.csv": (TRANSACTION_COLUMNS, _transactions(rng)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (header, rows) in files.items():
        path = out_dir / name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in write_sample():
        print(f"wrote {written}")
