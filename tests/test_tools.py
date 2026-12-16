import json

import pandas as pd
import pytest

from analyst.agent.tools import (
    ChartArtifact,
    CreateChartTool,
    QueryArtifact,
    RunSQLTool,
    ToolRegistry,
    format_result,
)
from analyst.data.store import QueryResult
from analyst.llm.client import ToolCall


@pytest.fixture
def registry(store):
    return ToolRegistry([RunSQLTool(store, preview_rows=3)])


def call(arguments: dict | str, name: str = "run_sql") -> ToolCall:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ToolCall("call_1", name, raw)


def test_spec_matches_openai_function_format(registry):
    spec = registry.specs[0]
    assert spec["type"] == "function"
    params = spec["function"]["parameters"]
    assert set(params["required"]) == {"sql", "purpose"}
    assert "title" not in params
    assert "title" not in params["properties"]["sql"]


def test_run_sql_returns_preview_for_llm_and_full_artifact(registry):
    result = registry.execute(
        call({"sql": "SELECT region FROM sales GROUP BY 1 ORDER BY 1", "purpose": "regions"})
    )
    assert result.ok
    assert result.content.startswith("6 row(s); showing the first 3")
    assert isinstance(result.artifact, QueryArtifact)
    assert len(result.artifact.df) == 6
    assert result.artifact.purpose == "regions"


@pytest.mark.parametrize(
    ("tool_call", "message"),
    [
        (call({"sql": "SELECT 1"}, name="delete_everything"), "Unknown tool"),
        (call("{not json"), "Invalid arguments"),
        (call({"sql": "SELECT 1"}), "Invalid arguments"),
        (call({"sql": "DROP TABLE sales", "purpose": "x"}), "Only read-only SELECT"),
        (call({"sql": "SELECT nope FROM sales", "purpose": "x"}), "nope"),
    ],
)
def test_failures_are_returned_to_the_llm_not_raised(registry, tool_call, message):
    result = registry.execute(tool_call)
    assert not result.ok
    assert result.content.startswith("Error:")
    assert message in result.content


def test_format_result_explains_empty_and_truncated_results():
    assert "0 rows" in format_result(QueryResult(pd.DataFrame({"a": []}), False), 10)
    text = format_result(QueryResult(pd.DataFrame({"a": range(5)}), True), 10)
    assert "truncated" in text


def test_format_result_rounds_numbers_and_handles_dates():
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-01"]), "x": [1.234567]})
    text = format_result(QueryResult(df, False), 10)
    assert "1.2346" in text
    assert "2024-01-01" in text


@pytest.fixture
def chart_registry(store):
    return ToolRegistry([CreateChartTool(store, preview_rows=5)])


def chart_args(**overrides) -> dict:
    args = {
        "sql": "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 2 DESC",
        "chart_type": "bar",
        "x": "region",
        "y": ["revenue"],
        "title": "Revenue by region",
        "purpose": "compare regions",
    }
    return {**args, **overrides}


def test_create_chart_returns_figure_and_data_for_the_llm(chart_registry):
    result = chart_registry.execute(call(chart_args(), name="create_chart"))
    assert result.ok
    assert isinstance(result.artifact, ChartArtifact)
    assert result.artifact.figure.data[0].type == "bar"
    assert result.content.startswith("Chart shown to the user: bar chart 'Revenue by region'.")
    assert "West" in result.content


def test_create_chart_spec_offers_chart_types_as_an_enum(chart_registry):
    params = chart_registry.specs[0]["function"]["parameters"]
    assert params["properties"]["chart_type"]["enum"] == [
        "bar",
        "line",
        "area",
        "pie",
        "scatter",
        "histogram",
    ]
    assert set(params["required"]) == {"sql", "chart_type", "x", "title", "purpose"}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sql": "SELECT * FROM sales", "x": "order_id", "y": ["revenue"]}, "Aggregate"),
        ({"sql": "DROP TABLE sales"}, "Only read-only SELECT"),
        ({"y": ["profit"]}, "Available: region, revenue"),
        ({"chart_type": "donut"}, "Invalid arguments"),
    ],
)
def test_create_chart_failures_go_back_to_the_llm(chart_registry, overrides, message):
    result = chart_registry.execute(call(chart_args(**overrides), name="create_chart"))
    assert not result.ok
    assert message in result.content


def test_truncated_scatter_is_plotted_with_a_sampling_hint(chart_registry):
    args = chart_args(
        sql="SELECT unit_price, quantity FROM sales",
        chart_type="scatter",
        x="unit_price",
        y=["quantity"],
    )
    result = chart_registry.execute(call(args, name="create_chart"))
    assert result.ok and result.artifact.truncated
    assert "USING SAMPLE 100 ROWS" in result.content
