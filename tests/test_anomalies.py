import numpy as np
import pandas as pd
import pytest
from conftest import load_sample

from analyst.analysis.anomalies import choose_group, detect_anomalies, robust_z
from analyst.errors import AnalysisError

PLANTED = {
    "ORD-000879",
    "ORD-002471",
    "ORD-003078",
    "ORD-004532",
    "ORD-006363",
    "ORD-000563",
    "ORD-001241",
    "ORD-002875",
    "ORD-002891",
    "ORD-003512",
    "2025-07-14",
}


def priced_products() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [("cheap", 10 + rng.normal(0, 0.5)) for _ in range(30)]
    rows += [("premium", 100 + rng.normal(0, 5)) for _ in range(30)]
    rows.append(("cheap", 100.0))
    df = pd.DataFrame(rows, columns=["product", "price"])
    df.insert(0, "item_id", [f"I{i}" for i in range(len(df))])
    return df


def test_robust_z_is_zero_at_the_median_and_ignores_outliers():
    z = robust_z(pd.Series([10, 11, 12, 13, 1000.0]))
    assert z[2] == 0
    assert abs(z[3]) < 2
    assert z[4] > 100


def test_robust_z_falls_back_when_most_values_are_identical():
    z = robust_z(pd.Series([39.0] * 50 + [390.0]))
    assert z.iloc[-1] > 10
    assert (z.iloc[:-1] == 0).all()
    assert (robust_z(pd.Series([5.0] * 10)) == 0).all()


def test_values_are_judged_against_their_own_group():
    report = detect_anomalies(priced_products(), "items")
    frame = report.to_frame()
    assert report.baselines["price"] == "within each product"
    assert frame["row_id"].tolist() == ["I60"]
    assert "for product cheap" in frame["reasons"][0]


def test_no_group_is_chosen_when_categories_do_not_explain_the_spread():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"colour": rng.choice(["red", "blue"], 200), "x": rng.normal(50, 5, 200)})
    assert choose_group(df, "x", exclude=set()) is None


def test_clean_normal_data_has_no_extreme_anomalies():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"value": rng.normal(100, 10, 2000)})
    frame = detect_anomalies(df, "t").to_frame()
    assert (frame["severity"] == "extreme").sum() == 0
    assert len(frame) <= 5


def test_negative_values_are_extreme_and_not_double_counted():
    df = pd.DataFrame({"qty": [1, 2, 3, 2, 1, 3, 2] * 50 + [-4]})
    frame = detect_anomalies(df, "t").to_frame()
    flagged = frame[frame["severity"] == "extreme"]
    assert len(flagged) == 1
    assert flagged["reasons"].iloc[0].startswith("qty -4 is negative")
    assert ";" not in flagged["reasons"].iloc[0]


def test_daily_volume_spikes_are_detected():
    rng = np.random.default_rng(3)
    days = pd.date_range("2024-01-01", periods=120, freq="D")
    counts = rng.poisson(10, len(days))
    counts[60] = 70
    dates = pd.Series(np.repeat(days, counts), name="created")
    report = detect_anomalies(pd.DataFrame({"created": dates}), "events")
    assert report.spike_dates == [days[60].date().isoformat()]
    assert report.daily_counts is not None


def test_sparse_dates_are_not_checked_for_spikes():
    dates = pd.Series(pd.date_range("2024-01-01", periods=50, freq="7D"), name="d")
    report = detect_anomalies(pd.DataFrame({"d": dates}), "t")
    assert report.spike_dates == []


def test_exact_duplicates_are_ignored_only_when_rows_have_ids():
    df = pd.concat([priced_products(), priced_products().head(3)])
    assert detect_anomalies(df, "items").duplicates_ignored == 3
    events = pd.DataFrame({"qty": [1, 2, 2, 2, 3]})
    assert detect_anomalies(events, "events").rows_checked == 5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"columns": ["nope"]}, "not found"),
        ({"columns": ["product"]}, "not numeric"),
        ({"group_by": "nope"}, "not found"),
        ({"date_column": "price"}, "not a date column"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, message):
    with pytest.raises(AnalysisError, match=message):
        detect_anomalies(priced_products(), "items", **kwargs)


def test_finds_every_planted_anomaly_in_the_sample_data_without_false_extremes():
    frame = detect_anomalies(load_sample("sales").df, "sales").to_frame()
    extreme = set(frame.loc[frame["severity"] == "extreme", "row_id"])
    assert extreme == PLANTED
    assert frame["severity"].iloc[: len(PLANTED)].eq("extreme").all()
