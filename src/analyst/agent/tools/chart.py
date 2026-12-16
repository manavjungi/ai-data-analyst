from dataclasses import dataclass

import plotly.graph_objects as go
from pydantic import BaseModel, Field

from analyst.agent.tools.base import Tool, ToolResult
from analyst.agent.tools.sql import QueryArtifact, format_result
from analyst.charts import ChartSpec, ChartType, build_figure
from analyst.data.sql_guard import validate_select
from analyst.data.store import DataStore
from analyst.errors import ChartError


@dataclass(frozen=True)
class ChartArtifact(QueryArtifact):
    title: str
    chart_type: str
    figure: go.Figure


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
