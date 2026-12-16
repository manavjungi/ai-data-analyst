from datetime import datetime

import pandas as pd
from conftest import load_sample

from analyst.analysis.quality import check_quality


def issues(report) -> dict[tuple[str, str, str], int]:
    return {(i.table, i.column, i.check): i.count for i in report.issues}


def test_finds_the_planted_quality_issues_in_the_sample_data():
    tables = {name: load_sample(name).df for name in ("sales", "customers", "products")}
    report = check_quality(tables)
    assert issues(report) == {
        ("sales", "", "duplicate rows"): 10,
        ("sales", "quantity", "unexpected negatives"): 2,
        ("sales", "revenue", "unexpected negatives"): 2,
        ("sales", "discount", "missing values"): 90,
        ("sales", "region", "missing values"): 30,
    }
    assert "sales.customer_id -> customers.customer_id: every value has a match" in report.passed
    assert "sales.product_id -> products.product_id: every value has a match" in report.passed


def test_finds_problems_in_a_messy_table():
    orders = pd.DataFrame(
        {
            "order_id": ["A1", "A2", "A2", "A3", "A4"],
            "region": ["West", "west ", "West", None, "East"],
            "customer_id": ["C1", "C9", "C1", "C1", "C2"],
            "shipped": pd.to_datetime(["2024-01-01"] * 4 + ["2030-01-01"]),
            "currency": ["GBP"] * 5,
        }
    )
    customers = pd.DataFrame({"customer_id": ["C1", "C2"], "name": ["Ann", "Bob"]})
    report = check_quality({"orders": orders, "customers": customers}, today=datetime(2026, 1, 1))

    found = issues(report)
    assert found[("orders", "order_id", "conflicting IDs")] == 1
    assert found[("orders", "region", "inconsistent categories")] == 3
    assert found[("orders", "region", "extra whitespace")] == 1
    assert found[("orders", "customer_id", "orphan keys")] == 1
    assert found[("orders", "shipped", "future dates")] == 1
    assert found[("orders", "currency", "constant column")] == 5
    by_check = {i.check: i for i in report.issues}
    assert by_check["orphan keys"].examples == ("C9",)
    assert by_check["missing values"].severity == "medium"


def test_clean_tables_have_no_issues():
    df = pd.DataFrame({"id": [1, 2, 3], "amount": [10.0, 20.0, 30.0], "kind": ["a", "b", "a"]})
    report = check_quality({"t": df})
    assert report.issues == []
    assert report.to_frame().empty


def test_report_frame_lists_high_severity_first():
    df = pd.DataFrame({"id": ["1", "2", "2"], "note": [None, None, "x"]})
    frame = check_quality({"t": df}).to_frame()
    assert frame["severity"].tolist()[0] == "high"
