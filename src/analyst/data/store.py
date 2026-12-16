import logging
import threading
from dataclasses import dataclass

import duckdb
import pandas as pd

from analyst.data.validation import ValidatedCSV
from analyst.errors import DataStoreError, QueryError

log = logging.getLogger(__name__)

MAX_LISTED_VALUES = 15  # list every value of a text column that has at most this many


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    dtype: str  # DuckDB SQL type: VARCHAR, BIGINT, DOUBLE, TIMESTAMP...
    null_pct: float
    approx_distinct: int  # HyperLogLog estimate: fast, slightly inexact on big columns
    min: str | None
    max: str | None
    values: tuple[str, ...] | None  # every distinct value, if there are few of them


@dataclass(frozen=True)
class TableInfo:
    name: str
    source_file: str
    row_count: int
    columns: tuple[ColumnInfo, ...]


@dataclass(frozen=True)
class QueryResult:
    df: pd.DataFrame
    truncated: bool  # True if the query produced more rows than we returned


class DataStore:
    def __init__(self, max_tables: int = 10, max_rows: int = 1000) -> None:
        self.max_tables = max_tables
        self.max_rows = max_rows
        self._con = duckdb.connect(":memory:")
        self._con.execute("SET enable_external_access = false")
        self._con.execute("SET lock_configuration = true")
        # One DuckDB connection must not be used by two threads at once, and requests are
        # served from a thread pool. Re-entrant so methods can call each other.
        self._lock = threading.RLock()
        self._tables: dict[str, TableInfo] = {}

    # --- tables ---------------------------------------------------------------------------

    @property
    def tables(self) -> list[TableInfo]:
        return list(self._tables.values())

    def get_table(self, name: str) -> TableInfo:
        if name not in self._tables:
            known = ", ".join(self._tables) or "none"
            raise DataStoreError(f"No table named '{name}'. Tables: {known}.")
        return self._tables[name]

    def add_table(self, upload: ValidatedCSV) -> TableInfo:
        with self._lock:
            if len(self._tables) >= self.max_tables:
                raise DataStoreError(f"You can load at most {self.max_tables} files per session.")
            name = self._unique_name(upload.table_name)
            self._con.register("_upload", upload.df)  # zero-copy view over the DataFrame
            try:
                # Copy into a real DuckDB table (columnar, owned by the DB), then drop the view.
                self._con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _upload')
            finally:
                self._con.unregister("_upload")
            info = self._describe(name, upload.original_filename)
            self._tables[name] = info
        log.info("table loaded", extra={"table": name, "rows": info.row_count})
        return info

    def drop_table(self, name: str) -> None:
        with self._lock:
            self.get_table(name)  # raises if unknown
            self._con.execute(f'DROP TABLE "{name}"')
            del self._tables[name]

    def _unique_name(self, base: str) -> str:
        name, n = base, 2
        while name in self._tables:
            name, n = f"{base}_{n}", n + 1
        return name

    # --- queries --------------------------------------------------------------------------

    def query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Run SQL and return at most max_rows rows as a typed DataFrame.

        We ask for one extra row: if it comes back, we know the result was truncated
        without counting the full result.
        """
        limit = max_rows or self.max_rows
        with self._lock:
            try:
                rel = self._con.sql(sql)
                if rel is None:  # statement produced no result set
                    return QueryResult(pd.DataFrame(), truncated=False)
                df = rel.limit(limit + 1).df()
            except duckdb.Error as e:
                raise QueryError(str(e)) from e
        return QueryResult(df.head(limit), truncated=len(df) > limit)

    # --- describing data for the LLM and the UI -------------------------------------------

    def _describe(self, name: str, source_file: str) -> TableInfo:
        cur = self._con.execute(f'SUMMARIZE "{name}"')
        fields = [d[0] for d in cur.description]
        stats = [dict(zip(fields, row, strict=True)) for row in cur.fetchall()]
        row_count = self._con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        columns = []
        for s in stats:
            values = None
            if s["column_type"] == "VARCHAR" and s["approx_unique"] <= 2 * MAX_LISTED_VALUES:
                rows = self._con.execute(
                    f'SELECT DISTINCT "{s["column_name"]}" FROM "{name}" '
                    f'WHERE "{s["column_name"]}" IS NOT NULL ORDER BY 1 '
                    f"LIMIT {MAX_LISTED_VALUES + 1}"
                ).fetchall()
                if len(rows) <= MAX_LISTED_VALUES:
                    values = tuple(str(r[0]) for r in rows)
            columns.append(
                ColumnInfo(
                    name=s["column_name"],
                    dtype=s["column_type"],
                    null_pct=float(s["null_percentage"] or 0),
                    approx_distinct=int(s["approx_unique"] or 0),
                    min=_short(s["min"]),
                    max=_short(s["max"]),
                    values=values,
                )
            )
        return TableInfo(name, source_file, int(row_count), tuple(columns))

    def schema_summary(self) -> str:
        """Compact, LLM-friendly description of every table. Goes into the system prompt."""
        if not self._tables:
            return "No tables loaded yet."
        blocks = []
        for t in self._tables.values():
            lines = [f"Table {t.name} ({t.row_count:,} rows, from '{t.source_file}')"]
            for c in t.columns:
                parts = [c.dtype]
                if c.null_pct:
                    parts.append(f"{c.null_pct:.1f}% null")
                if c.values is not None:
                    parts.append("values: " + ", ".join(f"'{v}'" for v in c.values))
                elif c.dtype == "VARCHAR":
                    parts.append(f"~{c.approx_distinct:,} distinct, e.g. '{c.min}'")
                else:
                    parts.append(f"range {c.min} .. {c.max}")
                lines.append(f"  - {c.name}: " + ", ".join(parts))
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def close(self) -> None:
        with self._lock:
            self._con.close()


def _short(value: object, limit: int = 40) -> str | None:
    if value is None:
        return None
    text = str(value).removesuffix(" 00:00:00")  # '2024-01-01 00:00:00' -> '2024-01-01'
    return text if len(text) <= limit else text[: limit - 3] + "..."
