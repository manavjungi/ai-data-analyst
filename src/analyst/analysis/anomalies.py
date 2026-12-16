from dataclasses import dataclass, field

import pandas as pd

from analyst.analysis.columns import (
    find_id_column,
    first_date_column,
    is_measure,
    is_text,
    measure_columns,
)
from analyst.errors import AnalysisError

Z_THRESHOLD = 3.5
EXTREME_Z = 10.0
MAD_TO_Z = 0.6745
MEAN_AD_TO_Z = 1.253314
MIN_GROUP_SIZE = 8
MAX_GROUP_CARDINALITY = 50
GROUP_SPREAD_RATIO = 0.8
NON_NEGATIVE_SHARE = 0.99
SPIKE_WINDOW_DAYS = 15
MIN_SPIKE_RATIO = 2.0
MIN_SPAN_DAYS = 30
MIN_MEDIAN_DAILY_ROWS = 3


@dataclass(frozen=True)
class Finding:
    row_id: str
    column: str
    kind: str
    value: float
    expected: float | None
    score: float
    reason: str

    @property
    def severity(self) -> str:
        return "extreme" if self.kind == "negative" or abs(self.score) >= EXTREME_Z else "unusual"


@dataclass
class AnomalyReport:
    table: str
    rows_checked: int
    duplicates_ignored: int
    baselines: dict[str, str]
    date_column: str | None
    findings: list[Finding] = field(default_factory=list)
    daily_counts: pd.Series | None = None

    @property
    def spike_dates(self) -> list[str]:
        return [f.row_id for f in self.findings if f.kind == "spike"]

    @property
    def spike_severity(self) -> dict[str, str]:
        return {f.row_id: f.severity for f in self.findings if f.kind == "spike"}

    def to_frame(self) -> pd.DataFrame:
        """One row per flagged record, most anomalous first."""
        columns = ["row_id", "severity", "score", "columns", "reasons"]
        if not self.findings:
            return pd.DataFrame(columns=columns)
        records = pd.DataFrame(
            {
                "row_id": f.row_id,
                "severity": f.severity,
                "score": abs(f.score),
                "column": f.column,
                "reason": f.reason,
            }
            for f in self.findings
        )
        merged = records.groupby("row_id", sort=False).agg(
            severity=("severity", lambda s: "extreme" if "extreme" in set(s) else "unusual"),
            score=("score", "max"),
            columns=("column", lambda s: ", ".join(dict.fromkeys(s))),
            reasons=("reason", "; ".join),
        )
        merged = merged.reset_index()
        merged["score"] = merged["score"].round(1)
        merged["rank"] = merged["severity"].eq("extreme")
        merged = merged.sort_values(["rank", "score"], ascending=False).drop(columns="rank")
        return merged.reset_index(drop=True)[columns]


def detect_anomalies(
    df: pd.DataFrame,
    table: str,
    columns: list[str] | None = None,
    group_by: str | None = None,
    date_column: str | None = None,
) -> AnomalyReport:
    _validate(df, columns, group_by, date_column)
    id_column = find_id_column(df)
    deduplicated = (df.drop_duplicates() if id_column else df).reset_index(drop=True)
    row_ids = (
        deduplicated[id_column].astype(str)
        if id_column
        else pd.Series([f"row {i + 1}" for i in deduplicated.index], index=deduplicated.index)
    )

    report = AnomalyReport(
        table=table,
        rows_checked=len(deduplicated),
        duplicates_ignored=len(df) - len(deduplicated),
        baselines={},
        date_column=date_column or first_date_column(deduplicated),
    )
    for column in columns or measure_columns(deduplicated):
        group = group_by or choose_group(deduplicated, column, exclude={id_column})
        report.baselines[column] = f"within each {group}" if group else "whole column"
        negatives = _negative_findings(deduplicated, column, row_ids)
        report.findings += negatives
        skip = {f.row_id for f in negatives}
        report.findings += _outlier_findings(deduplicated, column, group, row_ids, skip)

    if report.date_column:
        spikes, daily = _volume_spikes(deduplicated[report.date_column])
        report.findings += spikes
        report.daily_counts = daily
    return report


def robust_z(values: pd.Series) -> pd.Series:
    """Modified z-score: distance from the median in units of median absolute deviation."""
    median = values.median()
    deviations = (values - median).abs()
    mad = deviations.median()
    if mad > 0:
        return MAD_TO_Z * (values - median) / mad
    mean_ad = deviations.mean()
    if mean_ad > 0:
        return (values - median) / (MEAN_AD_TO_Z * mean_ad)
    return values * 0.0


def choose_group(df: pd.DataFrame, column: str, exclude: set[str | None]) -> str | None:
    """The category column that best explains the column's spread, if any explains enough."""
    values = df[column]
    overall = (values - values.median()).abs().mean()
    if not overall:
        return None
    best, best_ratio = None, GROUP_SPREAD_RATIO
    for candidate in df.columns:
        if candidate == column or candidate in exclude or not is_text(df[candidate]):
            continue
        if not 2 <= df[candidate].nunique() <= MAX_GROUP_CARDINALITY:
            continue
        group_median = values.groupby(df[candidate]).transform("median")
        ratio = (values - group_median).abs().mean() / overall
        if ratio < best_ratio:
            best, best_ratio = candidate, ratio
    return best


def _validate(
    df: pd.DataFrame, columns: list[str] | None, group_by: str | None, date_column: str | None
) -> None:
    requested = [*(columns or []), *([group_by] if group_by else [])]
    requested += [date_column] if date_column else []
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise AnalysisError(
            f"Column(s) {', '.join(missing)} not found. Available: {', '.join(df.columns)}."
        )
    not_numeric = [c for c in columns or [] if not is_measure(df[c])]
    if not_numeric:
        raise AnalysisError(f"Column(s) {', '.join(not_numeric)} are not numeric.")
    if date_column and not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        raise AnalysisError(f"Column '{date_column}' is not a date column.")


def _negative_findings(df: pd.DataFrame, column: str, row_ids: pd.Series) -> list[Finding]:
    values = df[column].dropna()
    negative = values < 0
    if not negative.any() or (~negative).mean() < NON_NEGATIVE_SHARE:
        return []
    share = (~negative).mean()
    return [
        Finding(
            row_id=row_ids[i],
            column=column,
            kind="negative",
            value=float(values[i]),
            expected=None,
            score=0.0,
            reason=f"{column} {_fmt(values[i])} is negative, but {share:.2%} of {column} "
            "values are zero or positive",
        )
        for i in values.index[negative]
    ]


def _outlier_findings(
    df: pd.DataFrame, column: str, group: str | None, row_ids: pd.Series, skip: set[str]
) -> list[Finding]:
    values = df[column].astype(float)
    if group:
        keys = df[group].astype(object).where(df[group].notna(), "(missing)")
        z = values.groupby(keys).transform(robust_z)
        expected = values.groupby(keys).transform("median")
        small = keys.map(keys.value_counts()) < MIN_GROUP_SIZE
        z = z.where(~small, robust_z(values))
        expected = expected.where(~small, values.median())
    else:
        keys = None
        z = robust_z(values)
        expected = pd.Series(values.median(), index=values.index)

    findings = []
    for i in z.index[z.abs() > Z_THRESHOLD]:
        if row_ids[i] in skip or pd.isna(values[i]):
            continue
        context = f" for {group} {keys[i]}" if group else ""
        ratio = (
            f", {values[i] / expected[i]:.0f}x"
            if expected[i] and values[i] / expected[i] >= 2
            else ""
        )
        findings.append(
            Finding(
                row_id=row_ids[i],
                column=column,
                kind="outlier",
                value=float(values[i]),
                expected=float(expected[i]),
                score=float(z[i]),
                reason=f"{column} {_fmt(values[i])} vs typical {_fmt(expected[i])}{context} "
                f"(robust z {z[i]:.1f}{ratio})",
            )
        )
    return findings


def _volume_spikes(dates: pd.Series) -> tuple[list[Finding], pd.Series | None]:
    dates = dates.dropna()
    if dates.empty or (dates.max() - dates.min()).days < MIN_SPAN_DAYS:
        return [], None
    daily = dates.dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0)
    if daily.median() < MIN_MEDIAN_DAILY_ROWS:
        return [], daily
    baseline = daily.rolling(SPIKE_WINDOW_DAYS, center=True, min_periods=5).median()
    z = robust_z(daily - baseline)
    spikes = (z > Z_THRESHOLD) & (daily >= MIN_SPIKE_RATIO * baseline.clip(lower=1))
    findings = [
        Finding(
            row_id=day.date().isoformat(),
            column=f"rows per day ({dates.name})",
            kind="spike",
            value=float(daily[day]),
            expected=float(baseline[day]),
            score=float(z[day]),
            reason=f"{day.date().isoformat()} had {daily[day]} rows vs a typical "
            f"{baseline[day]:.0f} on nearby days ({daily[day] / max(baseline[day], 1):.1f}x, "
            f"robust z {z[day]:.1f})",
        )
        for day in daily.index[spikes]
    ]
    return findings, daily


def _fmt(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
