"""A made-up clothing shop for the public demo (``make demo-world``).

Why made up? The H&M competition rules don't allow publishing their data, or anything
that could rebuild it (``docs/data_licences.md``). The public demo still needs a shop
whose recommendations make sense when a visitor clicks around. So this module invents
one, and writes it in the exact CSV format of the H&M files (``articles.csv``,
``customers.csv``, ``transactions_train.csv``). That way the normal pipeline
(``shelfsense data``, ``features``, ``train-retriever`` ...) runs on it unchanged.

How the shop is invented (every number is in ``configs/demo.yaml``):

1. **Articles.** Each one gets a product type (T-shirt, Jeans, Dress ...), a section
   (Womens, Mens, Kids, Sport) that sells that type, a colour, a price in the type's
   range, a popularity (a few hits, a long tail) and a launch day. Most were launched
   before the history starts; ``new_article_share`` arrive during it.
2. **Customers.** Each one shops mainly in one section, has 2 favourite product types and
   2 favourite colours, and shops more or less often (log-normal number of trips).
3. **Purchases.** On each trip a customer buys a few items. Each item is picked from the
   articles already launched that day, weighted by popularity x taste (favourite types
   and colours count more, other sections much less), with a boost for new arrivals that
   fades over a few weeks. Sometimes the customer re-buys something they had before.

So a customer's past purchases really do predict their next ones, and the models have
something to learn. The numbers are seeded: the same config always writes the same files.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml

DEFAULT_CONFIG: Final = Path("configs/demo.yaml")

# The H&M file headers, in their order. Columns the pipeline doesn't read are written
# as "0" (numbers) or a short placeholder, like the test sample does.
ARTICLE_COLUMNS: Final = (
    "article_id", "product_code", "prod_name", "product_type_no", "product_type_name",
    "product_group_name", "graphical_appearance_no", "graphical_appearance_name",
    "colour_group_code", "colour_group_name", "perceived_colour_value_id",
    "perceived_colour_value_name", "perceived_colour_master_id",
    "perceived_colour_master_name", "department_no", "department_name", "index_code",
    "index_name", "index_group_no", "index_group_name", "section_no", "section_name",
    "garment_group_no", "garment_group_name", "detail_desc",
)  # fmt: skip
CUSTOMER_COLUMNS: Final = (
    "customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency", "age",
    "postal_code",
)  # fmt: skip
TRANSACTION_COLUMNS: Final = ("t_dat", "customer_id", "article_id", "price", "sales_channel_id")

SECTIONS: Final = ("Womens", "Mens", "Kids", "Sport")
# How many customers shop mainly in each section (same order as SECTIONS).
SECTION_SHARES: Final = (0.5, 0.3, 0.1, 0.1)


@dataclass(frozen=True)
class ProductType:
    """One kind of product: its groups, who sells it, what it's made of, its price range."""

    name: str
    product_group: str
    garment_group: str
    sections: tuple[str, ...]
    materials: tuple[str, ...]
    price_range: tuple[float, float]


W, M, K, S = SECTIONS
PRODUCT_TYPES: Final = (
    ProductType(
        "T-shirt",
        "Garment Upper body",
        "Jersey Basic",
        (W, M, K, S),
        ("cotton", "organic cotton", "jersey"),
        (8, 20),
    ),
    ProductType(
        "Hoodie", "Garment Upper body", "Jersey Fancy", (W, M, K, S), ("cotton", "fleece"), (25, 45)
    ),
    ProductType(
        "Sweater",
        "Garment Upper body",
        "Knitwear",
        (W, M, K),
        ("wool-blend", "cotton", "cashmere-blend"),
        (25, 60),
    ),
    ProductType(
        "Cardigan",
        "Garment Upper body",
        "Knitwear",
        (W, K),
        ("wool-blend", "cotton", "mohair-blend"),
        (30, 60),
    ),
    ProductType(
        "Shirt",
        "Garment Upper body",
        "Shirts",
        (W, M, K),
        ("linen", "cotton", "flannel", "oxford"),
        (20, 45),
    ),
    ProductType(
        "Blouse", "Garment Upper body", "Blouses", (W,), ("satin", "viscose", "chiffon"), (20, 40)
    ),
    ProductType(
        "Jacket",
        "Garment Upper body",
        "Outdoor",
        (W, M, K, S),
        ("denim", "nylon", "corduroy"),
        (40, 90),
    ),
    ProductType(
        "Coat", "Garment Upper body", "Outdoor", (W, M), ("wool-blend", "twill"), (70, 130)
    ),
    ProductType(
        "Jeans",
        "Garment Lower body",
        "Trousers Denim",
        (W, M, K),
        ("denim", "stretch denim"),
        (30, 60),
    ),
    ProductType(
        "Trousers",
        "Garment Lower body",
        "Trousers",
        (W, M, K, S),
        ("twill", "linen", "cotton"),
        (25, 50),
    ),
    ProductType(
        "Shorts",
        "Garment Lower body",
        "Shorts",
        (W, M, K, S),
        ("cotton", "denim", "nylon"),
        (15, 30),
    ),
    ProductType(
        "Skirt", "Garment Lower body", "Skirts", (W, K), ("satin", "denim", "pleated"), (20, 40)
    ),
    ProductType(
        "Leggings",
        "Garment Lower body",
        "Jersey Basic",
        (W, K, S),
        ("jersey", "recycled"),
        (15, 30),
    ),
    ProductType(
        "Dress",
        "Garment Full body",
        "Dresses Ladies",
        (W, K),
        ("linen", "satin", "jersey", "cotton"),
        (25, 70),
    ),
    ProductType(
        "Jumpsuit", "Garment Full body", "Dresses Ladies", (W,), ("linen", "twill"), (35, 60)
    ),
    ProductType(
        "Sneakers", "Shoes", "Shoes", (W, M, K, S), ("canvas", "leather", "mesh"), (30, 70)
    ),
    ProductType("Boots", "Shoes", "Shoes", (W, M, K), ("leather", "suede"), (45, 90)),
    ProductType(
        "Bag", "Accessories", "Accessories", (W, M), ("canvas", "leather", "nylon"), (15, 50)
    ),
    ProductType("Cap", "Accessories", "Accessories", (W, M, K, S), ("cotton", "nylon"), (10, 20)),
    ProductType(
        "Scarf",
        "Accessories",
        "Accessories",
        (W, M),
        ("wool-blend", "cotton", "silk-blend"),
        (12, 25),
    ),
    ProductType(
        "Socks",
        "Socks & Tights",
        "Socks and Tights",
        (W, M, K, S),
        ("cotton", "wool-blend"),
        (5, 12),
    ),
    ProductType(
        "Sports bra", "Underwear", "Under-, Nightwear", (W, S), ("recycled", "jersey"), (15, 30)
    ),
    ProductType("Swimsuit", "Swimwear", "Swimwear", (W, K), ("recycled", "nylon"), (20, 40)),
    ProductType(
        "Pyjamas",
        "Nightwear",
        "Under-, Nightwear",
        (W, M, K),
        ("cotton", "flannel", "satin"),
        (20, 35),
    ),
)
STYLES: Final = (
    "Relaxed", "Slim", "Oversized", "Cropped", "Classic", "Ribbed", "Wide", "Soft",
    "Lightweight", "Tailored", "Boxy", "Fitted", "Washed", "Textured", "Everyday",
)  # fmt: skip
COLOURS: Final = (
    "Black", "White", "Off White", "Grey", "Beige", "Navy", "Light Blue", "Dark Green",
    "Khaki", "Brown", "Red", "Pink", "Yellow", "Lilac",
)  # fmt: skip
# How common each colour is in the catalogue (same order as COLOURS).
COLOUR_SHARES: Final = (16, 12, 6, 9, 7, 9, 6, 5, 5, 5, 5, 6, 4, 5)
CLUB_STATUSES: Final = ("ACTIVE", "ACTIVE", "ACTIVE", "ACTIVE", "PRE-CREATE")
NEWS_FREQUENCIES: Final = ("NONE", "NONE", "Regularly", "Monthly")
# H&M stores prices divided by a constant; configs/db.yaml multiplies them back by
# seed.price_scale (590) for display. Divide by the same number so the shop shows the
# prices chosen here.
PRICE_SCALE: Final = 590.0


@dataclass(frozen=True)
class WorldConfig:
    """The ``world:`` section of ``configs/demo.yaml``."""

    seed: int
    articles: int
    customers: int
    weeks: int
    last_day: dt.date
    trips_mean: float
    trips_spread: float
    extra_items_per_trip: float
    favourite_type_boost: float
    favourite_colour_boost: float
    other_section_weight: float
    repeat_chance: float
    new_article_share: float
    launch_boost: float
    launch_fade_days: float

    @classmethod
    def from_mapping(cls, section: dict[str, Any]) -> WorldConfig:
        expected = {f.name for f in fields(cls)}
        if set(section) != expected:
            missing, unknown = expected - set(section), set(section) - expected
            raise ValueError(
                f"demo world config: missing {sorted(missing)}, unknown {sorted(unknown)}"
            )
        values = dict(section)
        last_day = values.pop("last_day")
        if not isinstance(last_day, dt.date):
            last_day = dt.date.fromisoformat(str(last_day))
        config = cls(last_day=last_day, **values)
        if config.articles < 50 or config.customers < 50 or config.weeks < 3:
            raise ValueError("demo world needs at least 50 articles, 50 customers and 3 weeks")
        return config


def load_config(path: Path = DEFAULT_CONFIG) -> WorldConfig:
    with path.open(encoding="utf-8") as f:
        return WorldConfig.from_mapping(yaml.safe_load(f)["world"])


def _customer_id(i: int) -> str:
    """A 64-character hex id, like the real (hashed) ones."""
    return hashlib.sha256(f"shelfsense-demo-customer-{i}".encode()).hexdigest()


def _article_id(i: int) -> str:
    """A 10-digit id with a leading zero, like the real ones (0108775015)."""
    return f"0{700_000_000 + i * 1_001:09d}"


@dataclass(frozen=True)
class _Catalogue:
    ids: list[str]
    rows: list[list[str]]
    type_index: np.ndarray  # product type of each article (index into PRODUCT_TYPES)
    section_index: np.ndarray  # section of each article (index into SECTIONS)
    colour_index: np.ndarray  # colour of each article (index into COLOURS)
    price: np.ndarray  # display price
    popularity: np.ndarray  # base weight
    launch_day: np.ndarray  # day number (0 = first day of the history) it went on sale


def _articles(rng: np.random.Generator, config: WorldConfig, days: int) -> _Catalogue:
    n = config.articles
    type_index = rng.integers(len(PRODUCT_TYPES), size=n)
    colour_p = np.array(COLOUR_SHARES, dtype=float) / sum(COLOUR_SHARES)
    colour_index = rng.choice(len(COLOURS), size=n, p=colour_p)
    # A few hits and a long tail.
    popularity = rng.lognormal(0.0, 1.2, size=n)
    # New arrivals launch on a day inside the history; the rest were already on sale.
    is_new = rng.random(n) < config.new_article_share
    launch_day = np.where(is_new, rng.integers(1, days, size=n), -1)
    section_index = np.empty(n, dtype=np.int64)
    price = np.empty(n)
    rows = []
    for i in range(n):
        kind = PRODUCT_TYPES[int(type_index[i])]
        section = str(rng.choice(kind.sections))
        section_index[i] = SECTIONS.index(section)
        low, high = kind.price_range
        # Shop-style prices: whole amounts ending in 9 or .99.
        price[i] = round(float(rng.uniform(low, high))) - 0.01
        material = str(rng.choice(kind.materials))
        style = str(rng.choice(STYLES))
        colour = COLOURS[int(colour_index[i])]
        name = f"{style} {material} {kind.name.lower()}"
        row = dict.fromkeys(ARTICLE_COLUMNS, "0")
        row.update(
            article_id=_article_id(i),
            product_code=_article_id(i)[:7],
            prod_name=name[0].upper() + name[1:],
            product_type_no=str(PRODUCT_TYPES.index(kind)),
            product_type_name=kind.name,
            product_group_name=kind.product_group,
            graphical_appearance_name="Solid",
            colour_group_name=colour,
            perceived_colour_value_name="Medium",
            perceived_colour_master_name=colour,
            department_name=f"{section} {kind.garment_group}",
            index_code=section[0],
            index_name=section,
            index_group_name=section,
            section_name=section,
            garment_group_name=kind.garment_group,
            detail_desc=f"A made-up {kind.name.lower()} for the demo shop, not a real product.",
        )
        rows.append([row[c] for c in ARTICLE_COLUMNS])
    return _Catalogue(
        ids=[_article_id(i) for i in range(n)],
        rows=rows,
        type_index=type_index,
        section_index=section_index,
        colour_index=colour_index,
        price=price,
        popularity=popularity,
        launch_day=launch_day,
    )


def _customer_rows(rng: np.random.Generator, n: int) -> list[list[str]]:
    rows = []
    for i in range(n):
        news = str(rng.choice(NEWS_FREQUENCIES))
        fn_active = "1.0" if news != "NONE" else ""
        age = "" if rng.random() < 0.02 else f"{int(np.clip(rng.normal(34, 11), 16, 80))}.0"
        rows.append(
            [
                _customer_id(i),
                fn_active,
                fn_active,
                str(rng.choice(CLUB_STATUSES)),
                news,
                age,
                f"demo-postcode-{int(rng.integers(200))}",
            ]
        )
    return rows


def _transactions(
    rng: np.random.Generator, config: WorldConfig, catalogue: _Catalogue, days: int
) -> list[list[str]]:
    first_day = config.last_day - dt.timedelta(days=days - 1)
    day_numbers = np.arange(days)
    # Weekends are busier (a guess that makes the daily chart look like a shop).
    weekday = np.array([(first_day + dt.timedelta(days=int(d))).weekday() for d in day_numbers])
    day_p = np.where(weekday >= 5, 1.5, 1.0)
    day_p /= day_p.sum()
    section_p = np.array(SECTION_SHARES)
    prices = catalogue.price / PRICE_SCALE
    rows: list[list[str]] = []
    for c in range(config.customers):
        customer = _customer_id(c)
        section = int(rng.choice(len(SECTIONS), p=section_p))
        favourite_types = rng.choice(len(PRODUCT_TYPES), size=2, replace=False)
        favourite_colours = rng.choice(len(COLOURS), size=2, replace=False)
        taste = catalogue.popularity.copy()
        taste[np.isin(catalogue.type_index, favourite_types)] *= config.favourite_type_boost
        taste[np.isin(catalogue.colour_index, favourite_colours)] *= config.favourite_colour_boost
        taste[catalogue.section_index != section] *= config.other_section_weight
        trips = max(1, round(rng.lognormal(np.log(config.trips_mean), config.trips_spread)))
        bought: list[int] = []
        channel = "2" if rng.random() < 0.7 else "1"  # 2 = online, 1 = store
        for day in np.sort(rng.choice(day_numbers, size=trips, p=day_p)):
            on_sale = catalogue.launch_day <= day
            age = day - catalogue.launch_day
            fresh = np.where(
                catalogue.launch_day >= 0,
                1.0 + config.launch_boost * np.exp(-age / config.launch_fade_days),
                1.0,
            )
            weights = np.where(on_sale, taste * fresh, 0.0)
            weights /= weights.sum()
            for _ in range(1 + int(rng.poisson(config.extra_items_per_trip))):
                if bought and rng.random() < config.repeat_chance:
                    article = int(rng.choice(bought))
                else:
                    article = int(rng.choice(len(weights), p=weights))
                bought.append(article)
                date = (first_day + dt.timedelta(days=int(day))).isoformat()
                rows.append(
                    [date, customer, catalogue.ids[article], f"{prices[article]:.6f}", channel]
                )
    rows.sort(key=lambda r: r[0])  # The real file is sorted by date.
    return rows


def write_world(out_dir: Path, config: WorldConfig) -> dict[str, int]:
    """Write the three H&M-format CSVs to ``out_dir``; return the row count of each."""
    rng = np.random.default_rng(config.seed)
    days = config.weeks * 7
    catalogue = _articles(rng, config, days)
    customers = _customer_rows(rng, config.customers)
    transactions = _transactions(rng, config, catalogue, days)
    files = {
        "articles.csv": (ARTICLE_COLUMNS, catalogue.rows),
        "customers.csv": (CUSTOMER_COLUMNS, customers),
        "transactions_train.csv": (TRANSACTION_COLUMNS, transactions),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, (header, rows) in files.items():
        with (out_dir / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        counts[name] = len(rows)
    return counts
