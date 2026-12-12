"""Tests for src/shelfsense/data/ingest.py using tiny hand-written CSVs.

The CSVs copy the real H&M headers (including columns we drop) so the tests
catch a column being renamed or missing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import ingest

CUST_A = "a" * 64
CUST_B = "b" * 64

ARTICLES_CSV = """\
article_id,product_code,prod_name,product_type_no,product_type_name,product_group_name,graphical_appearance_no,graphical_appearance_name,colour_group_code,colour_group_name,perceived_colour_value_id,perceived_colour_value_name,perceived_colour_master_id,perceived_colour_master_name,department_no,department_name,index_code,index_name,index_group_no,index_group_name,section_no,section_name,garment_group_no,garment_group_name,detail_desc
0108775015,0108775,Strap top,253,Vest top,Garment Upper body,1010016,Solid,09,Black,4,Dark,5,Black,1676,Jersey Basic,A,Ladieswear,1,Ladieswear,16,Womens Everyday Basics,1002,Jersey Basic,"Jersey top, narrow straps"
108775044,0108775,Strap top,253,Vest top,Garment Upper body,1010016,Solid,10,White,3,Light,9,White,1676,Jersey Basic,A,Ladieswear,1,Ladieswear,16,Womens Everyday Basics,1002,Jersey Basic,"Jersey top, narrow straps"
0108775044,0108775,Strap top,253,Vest top,Garment Upper body,1010016,Solid,10,White,3,Light,9,White,1676,Jersey Basic,A,Ladieswear,1,Ladieswear,16,Womens Everyday Basics,1002,Jersey Basic,"Jersey top, narrow straps"
"""  # noqa: E501  (real header is one long line)

CUSTOMERS_CSV = f"""\
customer_id,FN,Active,club_member_status,fashion_news_frequency,age,postal_code
{CUST_B},1.0,1.0,ACTIVE,Regularly,24.0,zip1
{CUST_A},,,ACTIVE,NONE,,zip2
{CUST_A},,,ACTIVE,NONE,,zip2
"""

TRANSACTIONS_CSV = f"""\
t_dat,customer_id,article_id,price,sales_channel_id
2020-09-01,{CUST_B},0108775044,0.0508474576271186,2
2018-09-20,{CUST_A},0108775015,0.0508474576271186,2
2018-09-20,{CUST_A},0108775015,0.0508474576271186,2
2018-09-20,{CUST_A},0108775015,0.0508474576271186,2
2018-09-20,{CUST_A},0108775044,0.0338813559322034,1
"""


def write_raw(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "articles.csv").write_text(ARTICLES_CSV)
    (raw_dir / "customers.csv").write_text(CUSTOMERS_CSV)
    (raw_dir / "transactions_train.csv").write_text(TRANSACTIONS_CSV)
    return raw_dir


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    out = tmp_path / "processed"
    ingest.ingest_all(write_raw(tmp_path / "raw"), out)
    return out


def test_writes_one_parquet_per_table(processed: Path) -> None:
    names = sorted(p.name for p in processed.iterdir())
    assert names == [
        "articles.parquet",
        "customers.parquet",
        "raw_snapshot.json",
        "transactions.parquet",
    ]


def test_articles_types_and_leading_zero(processed: Path) -> None:
    df = pl.read_parquet(processed / "articles.parquet")
    assert df["article_id"].to_list() == ["0108775015", "0108775044"]
    assert df.schema["article_id"] == pl.String
    assert df.schema["colour_group_name"] == pl.Categorical
    # Columns we don't use are dropped.
    assert "detail_desc" not in df.columns
    assert "product_code" not in df.columns


def test_customers_dedupe_and_nullable_age(processed: Path) -> None:
    df = pl.read_parquet(processed / "customers.parquet")
    assert df.columns == ["customer_id", "age", "club_member_status", "fashion_news_frequency"]
    assert df["customer_id"].to_list() == [CUST_A, CUST_B]  # sorted, duplicate removed
    assert df.schema["age"] == pl.Int8
    assert df["age"].to_list() == [None, 24]


def test_news_frequency_none_spelling_is_normalised(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    (raw / "customers.csv").write_text(
        "customer_id,club_member_status,fashion_news_frequency,age\n"
        f"{CUST_A},ACTIVE,None,30\n{CUST_B},ACTIVE,NONE,31\n"
    )
    ingest.ingest_all(raw, tmp_path / "out", ["customers"])
    df = pl.read_parquet(tmp_path / "out" / "customers.parquet")
    assert df["fashion_news_frequency"].cast(pl.String).to_list() == ["NONE", "NONE"]


def test_transactions_duplicates_become_quantity(processed: Path) -> None:
    df = pl.read_parquet(processed / "transactions.parquet")
    assert df.schema == pl.Schema(
        {
            "t_dat": pl.Date,
            "customer_id": pl.String,
            "article_id": pl.String,
            "price": pl.Float32,
            "sales_channel_id": pl.Int8,
            "quantity": pl.UInt16,
        }
    )
    assert df.height == 3
    assert df["quantity"].sum() == 5  # every raw row is still counted
    first = df.row(0, named=True)
    assert str(first["t_dat"]) == "2018-09-20"
    assert first["article_id"] == "0108775015"
    assert first["quantity"] == 3


def test_running_twice_gives_identical_files(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")

    def digests(out: Path) -> dict[str, str]:
        ingest.ingest_all(raw, out)
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}

    first = digests(tmp_path / "out")
    again = digests(tmp_path / "out")  # overwrite in place
    fresh = digests(tmp_path / "other")
    assert first == again == fresh
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_results_report_rows_time_and_memory(tmp_path: Path) -> None:
    results = ingest.ingest_all(write_raw(tmp_path / "raw"), tmp_path / "out")
    by_table = {r.table: r for r in results}
    assert (by_table["transactions"].rows_in, by_table["transactions"].rows_out) == (5, 3)
    assert all(r.seconds >= 0 and r.peak_memory_mb > 0 for r in results)


def test_conflicting_rows_for_one_id_fail_loudly(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    with (raw / "customers.csv").open("a") as f:
        f.write(f"{CUST_A},,,LEFT CLUB,NONE,30.0,zip2\n")
    with pytest.raises(ValueError, match="share a customer_id"):
        ingest.ingest_all(raw, tmp_path / "out", tables=["customers"])


def test_missing_file_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Download the H&M CSVs"):
        ingest.ingest_all(tmp_path / "empty", tmp_path / "out")


def test_missing_column_is_reported(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    (raw / "transactions_train.csv").write_text("t_dat,customer_id,article_id\n")
    with pytest.raises(ValueError, match="missing columns"):
        ingest.ingest_all(raw, tmp_path / "out", tables=["transactions"])


def test_unknown_table_name_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown table"):
        ingest.ingest_all(tmp_path, tmp_path / "out", tables=["orders"])


def test_main_runs_from_the_command_line(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    out = tmp_path / "out"
    args = ["ingest", "--raw-dir", str(raw), "--out-dir", str(out), "--table", "articles"]
    assert CliRunner().invoke(app, args).exit_code == 0
    assert (out / "articles.parquet").is_file()


def test_empty_transactions_file_still_writes_columns(tmp_path: Path) -> None:
    raw = write_raw(tmp_path / "raw")
    (raw / "transactions_train.csv").write_text(TRANSACTIONS_CSV.splitlines()[0] + "\n")
    ingest.ingest_all(raw, tmp_path / "out", tables=["transactions"])
    df = pl.read_parquet(tmp_path / "out" / "transactions.parquet")
    assert df.height == 0
    assert "quantity" in df.columns
