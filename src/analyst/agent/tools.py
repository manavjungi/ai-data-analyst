import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field, ValidationError

from analyst.charts import ChartSpec, ChartType, build_figure
from analyst.data.sql_guard import validate_select
from analyst.data.store import DataStore, QueryResult
from analyst.errors import AnalystError, ChartError
from analyst.llm.client import ToolCall

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolResult:
    content: str
    ok: bool = True
    artifact: Any = None


@dataclass(frozen=True)
class QueryArtifact:
    sql: str
    purpose: str
    df: pd.DataFrame
    truncated: bool


@dataclass(frozen=True)
class ChartArtifact(QueryArtifact):
    title: str
    chart_type: str
    figure: go.Figure


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    args_model: ClassVar[type[BaseModel]]

    @abstractmethod
    def run(self, args: BaseModel) -> ToolResult: ...

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _strip_titles(self.args_model.model_json_schema()),
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    @property
    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        """Run a tool call. Failures come back as results so the LLM can correct itself."""
        tool = self._tools.get(call.name)
        if tool is None:
            return _error(f"Unknown tool '{call.name}'. Available: {', '.join(self._tools)}.")
        try:
            args = tool.args_model.model_validate(json.loads(call.arguments or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return _error(f"Invalid arguments for {call.name}: {e}")
        try:
            return tool.run(args)
        except AnalystError as e:
            log.info("tool error", extra={"tool": call.name, "error": str(e)})
            return _error(str(e))


class RunSQLArgs(BaseModel):
    sql: str = Field(description="A single read-only DuckDB SELECT statement.")
    purpose: str = Field(description="One short sentence describing what this query finds out.")


class RunSQLTool(Tool):
    name = "run_sql"
    description = (
        "Run one read-only DuckDB SELECT query against the loaded tables and return the "
        "result rows as CSV. Aggregate in SQL instead of fetching raw rows."
    )
    args_model = RunSQLArgs

    def __init__(self, store: DataStore, preview_rows: int = 30) -> None:
        self._store = store
        self._preview_rows = preview_rows

    def run(self, args: RunSQLArgs) -> ToolResult:
        sql = validate_select(args.sql, self._store.table_names)
        result = self._store.query(sql)
        artifact = QueryArtifact(sql, args.purpose, result.df, result.truncated)
        return ToolResult(content=format_result(result, self._preview_rows), artifact=artifact)


class CreateChartArgs(BaseModel):
    sql: str = Field(
        description="A single read-only DuckDB SELECT returning the data to plot, already "
        "aggregated."
    )
    chart_type: ChartType = Field(
        description="bar: compare categories. line or area: trends over time. pie: share of a "
        "total, at most 8 slices. scatter: relationship between two numeric columns. "
        "histogram: distribution of one numeric column."
    )
    x: str = Field(
        description="Result column for the x axis (category or date). For pie, the slice "
        "labels. For histogram, the numeric column."
    )
    y: list[str] = Field(
        default_factory=list,
        description="Numeric result column(s) to plot. Exactly one for pie and scatter. Empty "
        "for histogram.",
    )
    color: str = Field(
        default="", description="Optional result column that splits the data into series."
    )
    title: str = Field(description="Short chart title.")
    purpose: str = Field(description="One short sentence describing what the chart shows.")


class CreateChartTool(Tool):
    name = "create_chart"
    description = (
        "Run one read-only DuckDB SELECT and show its result to the user as a chart. Use it "
        "when the user asks to show, plot or visualise data, or when a trend or comparison is "
        "clearer as a chart. Returns the plotted data, so no separate run_sql call is needed."
    )
    args_model = CreateChartArgs

    def __init__(self, store: DataStore, preview_rows: int = 30) -> None:
        self._store = store
        self._preview_rows = preview_rows

    def run(self, args: CreateChartArgs) -> ToolResult:
        sql = validate_select(args.sql, self._store.table_names)
        result = self._store.query(sql)
        if result.truncated and args.chart_type not in ("scatter", "histogram"):
            raise ChartError(
                f"The query returned more than {len(result.df)} rows. Aggregate with GROUP BY "
                "or limit to the top categories before charting."
            )
        spec = ChartSpec.model_validate(args.model_dump(exclude={"sql", "purpose"}))
        figure, notes = build_figure(result.df, spec)
        if result.truncated:
            rows = len(result.df)
            notes.insert(
                0,
                f"Only the first {rows} rows were plotted. Add 'USING SAMPLE {rows} ROWS' after "
                "the table name to plot a random sample instead, and mention this to the user.",
            )
        artifact = ChartArtifact(
            sql=sql,
            purpose=args.purpose,
            df=result.df,
            truncated=result.truncated,
            title=args.title,
            chart_type=args.chart_type,
            figure=figure,
        )
        summary = f"Chart shown to the user: {args.chart_type} chart '{args.title}'."
        content = "\n".join([summary, *notes, format_result(result, self._preview_rows)])
        return ToolResult(content=content, artifact=artifact)


def format_result(result: QueryResult, preview_rows: int) -> str:
    df = result.df
    if df.empty:
        return "0 rows. Check the filters against the exact values listed in the schema."
    header = f"{len(df)} row(s)"
    if result.truncated:
        header += " (result truncated: aggregate or filter to see everything)"
    if len(df) > preview_rows:
        header += f"; showing the first {preview_rows}"
    preview = df.head(preview_rows).copy()
    numeric = preview.select_dtypes("number").columns
    preview[numeric] = preview[numeric].round(4)
    return f"{header}\n{preview.to_csv(index=False)}"


def _error(message: str) -> ToolResult:
    return ToolResult(content=f"Error: {message}", ok=False)


def _strip_titles(schema: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in cleaned:
        cleaned["properties"] = {k: _strip_titles(v) for k, v in cleaned["properties"].items()}
    return cleaned
