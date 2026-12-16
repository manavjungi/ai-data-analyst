import json

import pandas as pd
import pytest

from analyst.agent.tools import QueryArtifact, RunSQLTool, ToolRegistry, format_result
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
