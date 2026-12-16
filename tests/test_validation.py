import pandas as pd
import pytest
from conftest import MB, csv, load_sample

from analyst.data.validation import to_identifier, validate_csv
from analyst.errors import CSVValidationError

# --- files we must reject, with a helpful message --------------------------------------------


@pytest.mark.parametrize(
    ("filename", "raw", "message"),
    [
        ("data.xlsx", b"a,b\n1,2\n", "isn't a .csv"),
        ("data.csv", b"", "is empty"),
        ("data.csv", b"   \n\n", "is empty"),
        ("data.csv", b"PK\x03\x04rest-of-zip", "binary file"),
        ("data.csv", b"a,b\n", "no data rows"),
        ("data.csv", b"a,b\n1,2\n3,4,5,6\n", "malformed rows"),
    ],
)
def test_rejects_bad_files(filename, raw, message):
    with pytest.raises(CSVValidationError, match=message):
        validate_csv(filename, raw, MB)


def test_rejects_oversized_file():
    with pytest.raises(CSVValidationError, match="limit is"):
        validate_csv("big.csv", b"a\n" + b"1\n" * 1000, max_bytes=100)


# --- files we accept and repair --------------------------------------------------------------


def test_sample_sales_file_loads_with_dates_parsed():
    v = load_sample("sales")
    assert v.table_name == "sales"
    assert v.df.shape == (6899, 9)
    assert pd.api.types.is_datetime64_any_dtype(v.df["order_date"])
    assert any("duplicate" in w for w in v.warnings)


def test_detects_semicolon_delimiter():
    v = csv("region;revenue\nWest;10\nEast;20\n")
    assert v.delimiter == ";"
    assert list(v.df.columns) == ["region", "revenue"]


def test_falls_back_to_windows_encoding_and_warns():
    v = csv("item,price\nCafé,5\n", encoding="cp1252")  # é is invalid UTF-8 in cp1252 bytes
    assert v.encoding == "cp1252"
    assert v.df["item"][0] == "Café"
    assert any("isn't UTF-8" in w for w in v.warnings)


def test_cleans_and_deduplicates_column_names():
    v = csv("Order Date,order,2024 Sales,Amount,Amount\n2024-01-01,1,5,1,2\n")
    assert list(v.df.columns) == ["order_date", "order_col", "col_2024_sales", "amount", "amount_1"]
    assert v.column_renames["Order Date"] == "order_date"


def test_converts_currency_and_thousands_separators():
    v = csv('price\n"$1,200.50"\n€300\n"£2,000"\n')
    assert v.df["price"].tolist() == [1200.5, 300.0, 2000.0]


def test_reads_european_decimal_commas():
    # ';'-separated files use ',' as the decimal mark: "1,5" is 1.5, and must never become 15.
    v = csv("price;qty\n1,5;2\n2,25;3\n")
    assert v.df["price"].tolist() == [1.5, 2.25]
    assert v.df["qty"].tolist() == [2, 3]


def test_parses_day_first_dates_and_flags_ambiguity():
    clear = csv("d\n15/01/2024\n28/02/2024\n")
    assert clear.df["d"].tolist() == [pd.Timestamp("2024-01-15"), pd.Timestamp("2024-02-28")]
    ambiguous = csv("d\n03/04/2024\n05/06/2024\n")
    assert any("ambiguous" in w for w in ambiguous.warnings)


def test_drops_empty_columns_and_rows():
    v = csv("a,b,c\n1,,x\n,,\n2,,y\n")
    assert list(v.df.columns) == ["a", "c"]
    assert len(v.df) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Total Revenue ($)", "total_revenue"),
        ("  Region  ", "region"),
        ("2024", "col_2024"),
        ("select", "select_col"),
        ("!!!", "fallback"),
    ],
)
def test_to_identifier(raw, expected):
    assert to_identifier(raw, fallback="fallback") == expected
