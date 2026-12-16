from decimal import Decimal

import pandas as pd
import pytest

from analyst.charts import (
    MAX_PIE_SLICES,
    OUTLINE,
    PALETTE,
    SEVERITY_MARKERS,
    VOLUME_LINE,
    ChartSpec,
    build_figure,
    ink_for,
    label,
    volume_figure,
)
from analyst.errors import ChartError

MONTHLY = pd.DataFrame(
    {
        "month": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
        "revenue": [300.0, 100.0, 200.0],
        "orders": [3, 1, 2],
    }
)
REGIONS = pd.DataFrame({"region": ["West", "North", "East"], "revenue": [50.0, 30.0, 20.0]})


def spec(chart_type: str, x: str, y: list[str] | None = None, **kwargs) -> ChartSpec:
    return ChartSpec(chart_type=chart_type, x=x, y=y or [], title="Test chart", **kwargs)


@pytest.mark.parametrize(
    ("chart_type", "df", "x", "y", "trace_type"),
    [
        ("bar", REGIONS, "region", ["revenue"], "bar"),
        ("line", MONTHLY, "month", ["revenue"], "scatter"),
        ("area", MONTHLY, "month", ["revenue"], "scatter"),
        ("pie", REGIONS, "region", ["revenue"], "pie"),
        ("scatter", MONTHLY, "orders", ["revenue"], "scatter"),
        ("histogram", MONTHLY, "revenue", [], "histogram"),
    ],
)
def test_builds_each_chart_type(chart_type, df, x, y, trace_type):
    figure, notes = build_figure(df, spec(chart_type, x, y))
    assert figure.data[0].type == trace_type
    assert figure.layout.title.text == "Test chart"
    assert notes == []


def test_line_chart_is_sorted_by_x():
    figure, _ = build_figure(MONTHLY, spec("line", "month", ["revenue"]))
    assert list(figure.data[0].y) == [100.0, 200.0, 300.0]


def test_multiple_measures_and_color_series():
    figure, _ = build_figure(MONTHLY, spec("line", "month", ["revenue", "orders"]))
    assert len(figure.data) == 2
    by_region = pd.DataFrame({"m": [1, 1, 2, 2], "r": ["A", "B", "A", "B"], "v": [1, 2, 3, 4]})
    figure, _ = build_figure(by_region, spec("line", "m", ["v"], color="r"))
    assert len(figure.data) == 2


def test_long_category_labels_switch_bar_to_horizontal():
    df = pd.DataFrame({"product_name": ["Noise-Cancelling Headset", "USB-C Hub"], "rev": [2, 1]})
    figure, _ = build_figure(df, spec("bar", "product_name", ["rev"]))
    assert figure.data[0].orientation == "h"


def test_pie_groups_small_slices_into_other_and_keeps_the_total():
    df = pd.DataFrame({"p": [f"P{i}" for i in range(12)], "v": [float(i + 1) for i in range(12)]})
    figure, notes = build_figure(df, spec("pie", "p", ["v"]))
    assert len(figure.data[0].labels) == MAX_PIE_SLICES
    assert "Other" in list(figure.data[0].labels)
    assert sum(figure.data[0].values) == df["v"].sum()
    assert "Other" in notes[0]


def test_missing_categories_are_labelled_not_dropped():
    df = pd.DataFrame({"region": ["West", None], "revenue": [10.0, 5.0]})
    figure, _ = build_figure(df, spec("pie", "region", ["revenue"]))
    assert "(missing)" in list(figure.data[0].labels)


def test_decimal_values_from_sql_are_converted_to_numbers():
    df = pd.DataFrame({"region": ["A", "B"], "revenue": [Decimal("1.5"), Decimal("2.5")]})
    figure, _ = build_figure(df, spec("bar", "region", ["revenue"]))
    assert list(figure.data[0].y) == [1.5, 2.5]


def test_axis_labels_are_human_readable():
    assert label("total_revenue") == "Total revenue"
    figure, _ = build_figure(REGIONS, spec("bar", "region", ["revenue"]))
    assert figure.layout.xaxis.title.text == "Region"


@pytest.mark.parametrize(
    ("df", "chart_spec", "message"),
    [
        (REGIONS.iloc[0:0], spec("bar", "region", ["revenue"]), "no rows"),
        (REGIONS, spec("bar", "region", ["sales"]), "Available: region, revenue"),
        (REGIONS, spec("bar", "region"), "at least one numeric y"),
        (REGIONS, spec("bar", "revenue", ["region"]), "'region' is not numeric"),
        (REGIONS, spec("pie", "region", ["revenue", "revenue"]), "exactly one y"),
        (REGIONS, spec("pie", "region", ["revenue"], color="region"), "drop color"),
        (MONTHLY, spec("line", "month", ["revenue", "orders"], color="month"), "not both"),
        (REGIONS, spec("scatter", "region", ["revenue"]), "'region' is not numeric"),
        (
            pd.DataFrame({"r": ["A", "B"], "v": [5.0, -1.0]}),
            spec("pie", "r", ["v"]),
            "negative",
        ),
        (
            pd.DataFrame({"c": [f"c{i}" for i in range(40)], "v": range(40)}),
            spec("bar", "c", ["v"]),
            "too many",
        ),
    ],
)
def test_rejects_charts_that_would_mislead_or_fail(df, chart_spec, message):
    with pytest.raises(ChartError, match=message):
        build_figure(df, chart_spec)


def test_volume_figure_marks_spikes_by_severity():
    daily = pd.Series(
        [5, 6, 40, 5, 12], index=pd.date_range("2024-01-01", periods=5, freq="D"), name="rows"
    )
    figure = volume_figure(daily, {"2024-01-03": "extreme", "2024-01-05": "unusual"}, "Daily")
    names = [trace.name for trace in figure.data]
    assert names == ["Rows per day", "Extreme spike", "Unusual spike"]
    assert list(figure.data[1].y) == [40]
    assert figure.data[0].line.color == VOLUME_LINE
    assert figure.data[1].marker.color == SEVERITY_MARKERS["extreme"]["color"]
    assert figure.data[2].marker.color == SEVERITY_MARKERS["unusual"]["color"]
    assert figure.data[2].marker.line.color == SEVERITY_MARKERS["unusual"]["line"]["color"]


@pytest.mark.parametrize("chart_type", ["bar", "line", "area", "scatter", "histogram"])
def test_series_colors_come_from_the_palette_not_the_traces(chart_type):
    df = pd.DataFrame(
        {"month": [1, 2, 3, 4], "revenue": [1.0, 2.0, 3.0, 4.0], "kind": list("abab")}
    )
    figure, _ = build_figure(df, spec(chart_type, "month", ["revenue"], color="kind"))
    assert list(figure.layout.template.layout.colorway) == PALETTE
    for trace in figure.data:
        assert trace.marker.color is None
        assert getattr(trace, "line", None) is None or trace.line.color is None


def test_series_stay_distinguishable_without_color():
    df = pd.DataFrame(
        {"month": [1, 2, 1, 2], "revenue": [1.0, 2.0, 3.0, 4.0], "kind": list("aabb")}
    )
    line, _ = build_figure(df, spec("line", "month", ["revenue"], color="kind"))
    assert [trace.line.dash for trace in line.data] == ["solid", "dash"]
    scatter, _ = build_figure(df, spec("scatter", "month", ["revenue"], color="kind"))
    assert [trace.marker.symbol for trace in scatter.data] == ["circle", "square"]
    bar, _ = build_figure(df, spec("bar", "month", ["revenue"], color="kind"))
    assert all(trace.marker.line.color == OUTLINE["color"] for trace in bar.data)


def test_pie_labels_contrast_with_their_slice():
    figure, _ = build_figure(REGIONS, spec("pie", "region", ["revenue"]))
    assert list(figure.data[0].textfont.color) == [ink_for(shade) for shade in PALETTE[:3]]
    assert ink_for("#111111") == "#ffffff"
    assert ink_for("#d0d0d0") == "#000000"
