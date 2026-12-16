from dataclasses import dataclass

import pandas as pd
from pydantic import BaseModel, Field

from analyst.agent.tools.base import Tool, ToolResult
from analyst.data.sql_guard import validate_select
from analyst.data.store import DataStore, QueryResult


@dataclass(frozen=True)
class QueryArtifact:
    sql: str
    purpose: str
    df: pd.DataFrame
    truncated: bool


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
