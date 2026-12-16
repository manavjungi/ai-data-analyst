import logging
import threading
from dataclasses import dataclass

import duckdb
import pandas as pd

from analyst.data.validation import ValidatedCSV
from analyst.errors import DataStoreError, QueryError, TableNotFoundError

log = logging.getLogger(__name__)

MAX_LISTED_VALUES = 15


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    dtype: str
    null_pct: float
    approx_distinct: int
    min: str | None
    max: str | None
    values: tuple[str, ...] | None


@dataclass(frozen=True)
class TableInfo:
    name: str
    source_file: str
    row_count: int
    columns: tuple[ColumnInfo, ...]


@dataclass(frozen=True)
class QueryResult:
    df: pd.DataFrame
    truncated: bool


class DataStore:
    """Per-session, sandboxed DuckDB database holding the user's uploaded tables."""

    def __init__(
        self,
        max_tables: int = 10,
        max_rows: int = 1000,
        query_timeout_s: float = 10.0,
        memory_limit: str = "1GB",
    ) -> None:
        self.max_tables = max_tables
        self.max_rows = max_rows
        self.query_timeout_s = query_timeout_s
        self._con = duckdb.connect(":memory:")
        self._con.execute(f"SET memory_limit = '{memory_limit}'")
        self._con.execute("SET enable_external_access = false")
        self._con.execute("SET lock_configuration = true")
        self._lock = threading.RLock()
        self._tables: dict[str, TableInfo] = {}

    @property
    def tables(self) -> list[TableInfo]:
        return list(self._tables.values())

    @property
    def table_names(self) -> set[str]:
        return set(self._tables)

    def get_table(self, name: str) -> TableInfo:
        if name not in self._tables:
            known = ", ".join(self._tables) or "none"
            raise TableNotFoundError(f"No table named '{name}'. Tables: {known}.")
        return self._tables[name]

    def add_table(self, upload: ValidatedCSV) -> TableInfo:
        with self._lock:
            if len(self._tables) >= self.max_tables:
                raise DataStoreError(f"You can load at most {self.max_tables} files per session.")
            name = self._unique_name(upload.table_name)
            self._con.register("_upload", upload.df)
            try:
                self._con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _upload')
            finally:
                self._con.unregister("_upload")
            info = self._describe(name, upload.original_filename)
            self._tables[name] = info
        log.info("table loaded", extra={"table": name, "rows": info.row_count})
        return info

    def drop_table(self, name: str) -> None:
        with self._lock:
            self.get_table(name)
            self._con.execute(f'DROP TABLE "{name}"')
            del self._tables[name]

    def query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Run SQL and return at most `max_rows` rows, flagging whether more existed."""
        limit = max_rows or self.max_rows
        with self._lock:
            timer = threading.Timer(self.query_timeout_s, self._con.interrupt)
            timer.start()
            try:
                rel = self._con.sql(sql)
                if rel is None:
                    return QueryResult(pd.DataFrame(), truncated=False)
                df = rel.limit(limit + 1).df()
            except duckdb.InterruptException as e:
                raise QueryError(
                    f"Query exceeded the {self.query_timeout_s:g}s time limit. "
                    "Aggregate more or filter the data."
                ) from e
            except duckdb.Error as e:
                raise QueryError(str(e)) from e
            finally:
                timer.cancel()
        return QueryResult(df.head(limit), truncated=len(df) > limit)

    def fetch_table(self, name: str) -> pd.DataFrame:
        """The complete table, for in-process analysis that needs every row."""
        self.get_table(name)
        with self._lock:
            return self._con.sql(f'SELECT * FROM "{name}"').df()

    def schema_summary(self) -> str:
        """Compact description of every table, used as context for the LLM."""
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

    def _unique_name(self, base: str) -> str:
        name, n = base, 2
        while name in self._tables:
            name, n = f"{base}_{n}", n + 1
        return name

    def _describe(self, name: str, source_file: str) -> TableInfo:
        cur = self._con.execute(f'SUMMARIZE "{name}"')
        fields = [d[0] for d in cur.description]
        stats = [dict(zip(fields, row, strict=True)) for row in cur.fetchall()]
        row_count = self._con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        columns = tuple(self._column_info(name, s) for s in stats)
        return TableInfo(name, source_file, int(row_count), columns)

    def _column_info(self, table: str, stats: dict) -> ColumnInfo:
        column = stats["column_name"]
        values = None
        if stats["column_type"] == "VARCHAR" and stats["approx_unique"] <= 2 * MAX_LISTED_VALUES:
            rows = self._con.execute(
                f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL '
                f"ORDER BY 1 LIMIT {MAX_LISTED_VALUES + 1}"
            ).fetchall()
            if len(rows) <= MAX_LISTED_VALUES:
                values = tuple(str(r[0]) for r in rows)
        return ColumnInfo(
            name=column,
            dtype=stats["column_type"],
            null_pct=float(stats["null_percentage"] or 0),
            approx_distinct=int(stats["approx_unique"] or 0),
            min=_short(stats["min"]),
            max=_short(stats["max"]),
            values=values,
        )


def _short(value: object, limit: int = 40) -> str | None:
    if value is None:
        return None
    text = str(value).removesuffix(" 00:00:00")
    return text if len(text) <= limit else text[: limit - 3] + "..."
