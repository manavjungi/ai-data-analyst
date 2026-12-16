from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from analyst.agent.tools.base import Tool, ToolResult
from analyst.analysis.anomalies import Z_THRESHOLD, AnomalyReport, detect_anomalies
from analyst.analysis.quality import QualityReport, check_quality
from analyst.charts import volume_figure
from analyst.data.store import DataStore


@dataclass(frozen=True)
class AnomalyArtifact:
    table: str
    df: pd.DataFrame
    report: AnomalyReport
    figure: go.Figure | None = None


@dataclass(frozen=True)
class QualityArtifact:
    df: pd.DataFrame
    report: QualityReport


class DetectAnomaliesArgs(BaseModel):
    table: str = Field(description="Table to check, usually the main transactions table.")
    columns: list[str] = Field(
        default_factory=list,
        description="Numeric columns to check. Empty checks every numeric measure column.",
    )
    group_by: str = Field(
        default="",
        description="Category column that defines what is normal, for example product_id. "
        "Empty chooses the best one for each column automatically.",
    )
    date_column: str = Field(
        default="",
        description="Date column for daily volume spikes. Empty uses the first date column.",
    )
    purpose: str = Field(description="One short sentence describing what is being checked.")


class DetectAnomaliesTool(Tool):
    name = "detect_anomalies"
    description = (
        "Find anomalies in a table with robust statistics: values far from the typical value "
        "for their group (modified z-score using the median and MAD), negative values in "
        "columns that are otherwise never negative, and days with unusually many rows. "
        "Returns every flagged record with the reason it was flagged."
    )
    args_model = DetectAnomaliesArgs

    def __init__(self, store: DataStore, max_listed: int = 15) -> None:
        self._store = store
        self._max_listed = max_listed

    def run(self, args: DetectAnomaliesArgs) -> ToolResult:
        df = self._store.fetch_table(args.table)
        report = detect_anomalies(
            df,
            args.table,
            columns=args.columns or None,
            group_by=args.group_by or None,
            date_column=args.date_column or None,
        )
        frame = report.to_frame()
        figure = None
        if report.daily_counts is not None and report.spike_dates:
            figure = volume_figure(
                report.daily_counts, report.spike_severity, f"Daily rows in {args.table}"
            )
        artifact = AnomalyArtifact(args.table, frame, report, figure)
        return ToolResult(content=self._describe(report, frame), artifact=artifact)

    def _describe(self, report: AnomalyReport, frame: pd.DataFrame) -> str:
        lines = [f"Checked {report.rows_checked:,} rows of {report.table}"]
        if report.duplicates_ignored:
            lines[0] += f" ({report.duplicates_ignored} exact duplicate rows ignored)"
        baselines = "; ".join(f"{col}: {base}" for col, base in report.baselines.items())
        lines.append(f"Baselines: {baselines or 'no numeric measure columns'}.")
        if report.date_column:
            lines.append(f"Daily row counts checked using {report.date_column}.")
        lines.append(
            f"Method: modified z-score from the median and MAD; |z| > {Z_THRESHOLD} is flagged, "
            "|z| >= 10 or an unexpected negative value is extreme."
        )
        if frame.empty:
            lines.append("No anomalies found.")
            return "\n".join(lines)

        extreme = frame[frame["severity"] == "extreme"]
        unusual = frame[frame["severity"] == "unusual"]
        lines.append(f"Extreme anomalies ({len(extreme)}):")
        lines += [f"- {r.row_id}: {r.reasons}" for r in extreme.head(self._max_listed).itertuples()]
        if len(extreme) > self._max_listed:
            lines.append(f"- ...and {len(extreme) - self._max_listed} more")
        if not unusual.empty:
            lines.append(f"Unusual but milder values ({len(unusual)}), strongest first:")
            lines += [f"- {r.row_id}: {r.reasons}" for r in unusual.head(5).itertuples()]
        return "\n".join(lines)


class CheckDataQualityArgs(BaseModel):
    tables: list[str] = Field(
        default_factory=list, description="Tables to check. Empty checks every loaded table."
    )
    purpose: str = Field(description="One short sentence describing what is being checked.")


class CheckDataQualityTool(Tool):
    name = "check_data_quality"
    description = (
        "Check tables for data quality problems: duplicate rows, conflicting IDs, missing "
        "values, inconsistent category spellings, extra whitespace, unexpected negatives, "
        "future dates and keys that have no match in a related table."
    )
    args_model = CheckDataQualityArgs

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def run(self, args: CheckDataQualityArgs) -> ToolResult:
        names = args.tables or sorted(self._store.table_names)
        tables = {name: self._store.fetch_table(name) for name in names}
        report = check_quality(tables)
        frame = report.to_frame()
        return ToolResult(
            content=_describe_quality(report), artifact=QualityArtifact(frame, report)
        )


def _describe_quality(report: QualityReport) -> str:
    checked = ", ".join(f"{name} ({rows:,} rows)" for name, rows in report.row_counts.items())
    lines = [f"Checked {checked}."]
    if report.issues:
        lines.append(f"Issues ({len(report.issues)}):")
        for issue in sorted(
            report.issues, key=lambda i: ("high", "medium", "low").index(i.severity)
        ):
            where = f"{issue.table}.{issue.column}" if issue.column else issue.table
            examples = f" Examples: {', '.join(issue.examples)}." if issue.examples else ""
            lines.append(
                f"- [{issue.severity}] {where}: {issue.check}, {issue.count:,}. "
                f"{issue.detail}.{examples}"
            )
    else:
        lines.append("No issues found.")
    if report.passed:
        lines.append("Passed: " + "; ".join(report.passed) + ".")
    return "\n".join(lines)
