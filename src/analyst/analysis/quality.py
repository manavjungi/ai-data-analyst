import re
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from analyst.analysis.columns import find_id_column, is_id_name, is_measure, is_text

MAX_CATEGORY_CARDINALITY = 50
NON_NEGATIVE_SHARE = 0.99
KEY_CANDIDATE_UNIQUENESS = 0.5
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass(frozen=True)
class QualityIssue:
    table: str
    column: str
    check: str
    severity: str
    count: int
    detail: str
    examples: tuple[str, ...] = ()


@dataclass
class QualityReport:
    row_counts: dict[str, int]
    issues: list[QualityIssue] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        columns = ["severity", "table", "column", "check", "count", "detail", "examples"]
        if not self.issues:
            return pd.DataFrame(columns=columns)
        frame = pd.DataFrame(
            {
                "severity": i.severity,
                "table": i.table,
                "column": i.column,
                "check": i.check,
                "count": i.count,
                "detail": i.detail,
                "examples": ", ".join(i.examples),
            }
            for i in self.issues
        )
        order = frame["severity"].map(SEVERITY_ORDER)
        return (
            frame.assign(_o=order)
            .sort_values(["_o", "count"], ascending=[True, False])
            .drop(columns="_o")
            .reset_index(drop=True)[columns]
        )


def check_quality(tables: dict[str, pd.DataFrame], today: datetime | None = None) -> QualityReport:
    report = QualityReport(row_counts={name: len(df) for name, df in tables.items()})
    now = pd.Timestamp(today or datetime.now())
    for name, df in tables.items():
        _duplicates(report, name, df)
        for column in df.columns:
            series = df[column]
            _missing(report, name, column, series)
            if is_text(series):
                _text_problems(report, name, column, series)
            elif is_measure(series) and not is_id_name(str(column)):
                _negatives(report, name, column, series)
            elif pd.api.types.is_datetime64_any_dtype(series):
                _future_dates(report, name, column, series, now)
            if series.nunique(dropna=True) == 1 and len(series) > 1:
                _add(
                    report,
                    name,
                    column,
                    "constant column",
                    "low",
                    len(series),
                    f"every row has the value {series.dropna().iloc[0]!r}",
                )
    _foreign_keys(report, tables)
    return report


def _add(
    report: QualityReport,
    table: str,
    column: str,
    check: str,
    severity: str,
    count: int,
    detail: str,
    examples: list[object] | None = None,
) -> None:
    shown = tuple(str(e) for e in (examples or [])[:5])
    report.issues.append(QualityIssue(table, column, check, severity, count, detail, shown))


def _duplicates(report: QualityReport, table: str, df: pd.DataFrame) -> None:
    id_column = find_id_column(df, KEY_CANDIDATE_UNIQUENESS)
    duplicated = df.duplicated()
    if duplicated.any():
        examples = df.loc[duplicated, id_column].tolist() if id_column else []
        _add(
            report,
            table,
            "",
            "duplicate rows",
            "high",
            int(duplicated.sum()),
            "exact duplicate rows inflate counts and totals",
            examples,
        )
    else:
        report.passed.append(f"{table}: no exact duplicate rows")

    if id_column:
        unique_rows = df.drop_duplicates()
        conflicts = unique_rows[id_column].duplicated(keep=False)
        if conflicts.any():
            ids = unique_rows.loc[conflicts, id_column].unique().tolist()
            _add(
                report,
                table,
                id_column,
                "conflicting IDs",
                "high",
                len(ids),
                f"the same {id_column} appears on rows with different values",
                ids,
            )
        else:
            report.passed.append(f"{table}.{id_column}: every ID identifies one record")


def _missing(report: QualityReport, table: str, column: str, series: pd.Series) -> None:
    missing = int(series.isna().sum())
    if not missing:
        return
    share = missing / len(series)
    severity = "high" if share > 0.2 else "medium" if share > 0.05 else "low"
    _add(
        report,
        table,
        column,
        "missing values",
        severity,
        missing,
        f"{share:.1%} of rows have no {column}",
    )


def _text_problems(report: QualityReport, table: str, column: str, series: pd.Series) -> None:
    values = series.dropna().astype(str)
    padded = values[values != values.str.strip()]
    if not padded.empty:
        _add(
            report,
            table,
            column,
            "extra whitespace",
            "low",
            len(padded),
            "values with leading or trailing spaces",
            [repr(v) for v in padded.unique()],
        )
    distinct = values.unique()
    if len(distinct) > MAX_CATEGORY_CARDINALITY:
        return
    variants: dict[str, set[str]] = {}
    for value in distinct:
        variants.setdefault(re.sub(r"\s+", " ", value.strip().lower()), set()).add(value)
    clashes = [sorted(v) for v in variants.values() if len(v) > 1]
    if clashes:
        rows = int(values.isin({x for group in clashes for x in group}).sum())
        _add(
            report,
            table,
            column,
            "inconsistent categories",
            "medium",
            rows,
            "the same category is spelled in different ways",
            [" / ".join(group) for group in clashes],
        )


def _negatives(report: QualityReport, table: str, column: str, series: pd.Series) -> None:
    values = series.dropna()
    negative = values < 0
    if negative.any() and (~negative).mean() >= NON_NEGATIVE_SHARE:
        _add(
            report,
            table,
            column,
            "unexpected negatives",
            "high",
            int(negative.sum()),
            "negative values in a column that is otherwise never negative",
            values[negative].tolist(),
        )


def _future_dates(
    report: QualityReport, table: str, column: str, series: pd.Series, now: pd.Timestamp
) -> None:
    future = series[series > now]
    if not future.empty:
        _add(
            report,
            table,
            column,
            "future dates",
            "medium",
            len(future),
            f"dates after {now.date()}",
            [d.date() for d in future.head(5)],
        )


def _foreign_keys(report: QualityReport, tables: dict[str, pd.DataFrame]) -> None:
    for parent, parent_df in tables.items():
        for key in parent_df.columns:
            if not is_id_name(str(key)) or not parent_df[key].dropna().is_unique:
                continue
            known = set(parent_df[key].dropna())
            for child, child_df in tables.items():
                if child == parent or key not in child_df.columns or child_df[key].is_unique:
                    continue
                values = child_df[key].dropna()
                orphans = values[~values.isin(known)]
                link = f"{child}.{key} -> {parent}.{key}"
                if orphans.empty:
                    report.passed.append(f"{link}: every value has a match")
                else:
                    _add(
                        report,
                        child,
                        key,
                        "orphan keys",
                        "high",
                        len(orphans),
                        f"{link}: values with no matching {parent} record",
                        orphans.unique().tolist(),
                    )
