from collections.abc import Callable
from typing import Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from pydantic import BaseModel, Field

from analyst.errors import ChartError

ChartType = Literal["bar", "line", "area", "pie", "scatter", "histogram"]

MAX_BAR_CATEGORIES = 30
MAX_PIE_SLICES = 8
HORIZONTAL_LABEL_LENGTH = 14
PALETTE = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
TEMPLATE = go.layout.Template(pio.templates["plotly_white"])
TEMPLATE.layout.colorway = PALETTE


class ChartSpec(BaseModel):
    chart_type: ChartType
    x: str
    y: list[str] = Field(default_factory=list)
    color: str = ""
    title: str


def build_figure(df: pd.DataFrame, spec: ChartSpec) -> tuple[go.Figure, list[str]]:
    """Build a Plotly figure from query results. Returns the figure and notes for the LLM."""
    if df.empty:
        raise ChartError("The query returned no rows to chart.")
    _check_columns(df, spec)
    df = _coerce_numeric(df, spec)
    df = _label_missing_categories(df, spec)
    notes: list[str] = []
    figure = _BUILDERS[spec.chart_type](df, spec, notes)
    _release_trace_colors(figure)
    figure.update_layout(
        template=TEMPLATE,
        title={"text": spec.title, "x": 0.02},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        legend_title_text=label(spec.color) if spec.color else None,
    )
    return figure, notes


SEVERITY_COLORS = {"extreme": "#dc3c3d", "unusual": "#f18a59"}


def volume_figure(daily: pd.Series, flagged: dict[str, str], title: str) -> go.Figure:
    """Daily row counts as a line, with flagged days (date -> severity) marked by severity."""
    frame = daily.rename_axis("date").reset_index(name="rows")
    figure = px.line(frame, x="date", y="rows", labels={"date": "Date", "rows": "Rows per day"})
    _release_trace_colors(figure)
    figure.data[0].name = "Rows per day"
    days = frame["date"].dt.strftime("%Y-%m-%d")
    for severity, color in SEVERITY_COLORS.items():
        marked = frame[days.map(flagged).eq(severity)]
        if not marked.empty:
            figure.add_scatter(
                x=marked["date"],
                y=marked["rows"],
                mode="markers",
                name=f"{severity.capitalize()} spike",
                marker={"color": color, "size": 11},
            )
    figure.update_layout(
        template=TEMPLATE,
        title={"text": title, "x": 0.02},
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right", "yanchor": "bottom"},
    )
    return figure


def _release_trace_colors(figure: go.Figure) -> None:
    """Drop the fixed colors Plotly Express assigns so the template or app theme decides."""
    for trace in figure.data:
        for part in (getattr(trace, "marker", None), getattr(trace, "line", None)):
            if isinstance(getattr(part, "color", None), str):
                part.color = None


def label(column: str) -> str:
    text = column.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _labels(df: pd.DataFrame) -> dict[str, str]:
    return {c: label(c) for c in df.columns}


def _check_columns(df: pd.DataFrame, spec: ChartSpec) -> None:
    requested = [spec.x, *spec.y, *([spec.color] if spec.color else [])]
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise ChartError(
            f"Column(s) {', '.join(missing)} not in the query result. "
            f"Available: {', '.join(map(str, df.columns))}."
        )
    if spec.chart_type != "histogram" and not spec.y:
        raise ChartError(f"A {spec.chart_type} chart needs at least one numeric y column.")
    if spec.chart_type in ("pie", "scatter") and len(spec.y) != 1:
        raise ChartError(f"A {spec.chart_type} chart takes exactly one y column.")
    if len(spec.y) > 1 and spec.color:
        raise ChartError("Use either several y columns or a color column, not both.")
    if spec.chart_type == "pie" and spec.color:
        raise ChartError("A pie chart takes one category (x) and one value (y); drop color.")


def _coerce_numeric(df: pd.DataFrame, spec: ChartSpec) -> pd.DataFrame:
    numeric_columns = list(spec.y)
    if spec.chart_type in ("scatter", "histogram"):
        numeric_columns.append(spec.x)
    df = df.copy()
    for column in numeric_columns:
        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column]):
            continue
        if spec.chart_type == "histogram" and pd.api.types.is_datetime64_any_dtype(df[column]):
            continue
        try:
            df[column] = pd.to_numeric(df[column])
        except (TypeError, ValueError) as e:
            raise ChartError(f"Column '{column}' is not numeric, so it can't be plotted.") from e
    return df


def _label_missing_categories(df: pd.DataFrame, spec: ChartSpec) -> pd.DataFrame:
    for column in (spec.x, spec.color):
        if not column or (spec.chart_type in ("scatter", "histogram") and column == spec.x):
            continue
        series = df[column]
        if series.isna().any() and not (
            pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series)
        ):
            df = df.assign(**{column: series.astype(object).fillna("(missing)")})
    return df


def _bar(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    categories = df[spec.x].nunique()
    if categories > MAX_BAR_CATEGORIES:
        raise ChartError(
            f"{categories} categories is too many for a bar chart. "
            f"Limit the query to the top {MAX_BAR_CATEGORIES} or fewer."
        )
    y = spec.y if len(spec.y) > 1 else spec.y[0]
    color = spec.color or None
    if df[spec.x].astype(str).str.len().max() > HORIZONTAL_LABEL_LENGTH:
        return px.bar(
            df.iloc[::-1],
            x=y,
            y=spec.x,
            color=color,
            orientation="h",
            barmode="group",
            labels=_labels(df),
        )
    return px.bar(df, x=spec.x, y=y, color=color, barmode="group", labels=_labels(df))


def _line(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    y = spec.y if len(spec.y) > 1 else spec.y[0]
    return px.line(
        df.sort_values(spec.x),
        x=spec.x,
        y=y,
        color=spec.color or None,
        markers=len(df) <= 60,
        labels=_labels(df),
    )


def _area(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    y = spec.y if len(spec.y) > 1 else spec.y[0]
    return px.area(
        df.sort_values(spec.x), x=spec.x, y=y, color=spec.color or None, labels=_labels(df)
    )


def _pie(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    value = spec.y[0]
    if (df[value] < 0).any():
        raise ChartError("A pie chart can't show negative values. Use a bar chart instead.")
    data = df[[spec.x, value]].groupby(spec.x, as_index=False, sort=False)[value].sum()
    if len(data) > MAX_PIE_SLICES:
        data = data.sort_values(value, ascending=False)
        top = data.head(MAX_PIE_SLICES - 1)
        other = pd.DataFrame(
            {spec.x: ["Other"], value: [data[value].iloc[MAX_PIE_SLICES - 1 :].sum()]}
        )
        notes.append(
            f"Grouped the smallest {len(data) - len(top)} categories into 'Other' "
            f"to keep the pie to {MAX_PIE_SLICES} slices."
        )
        data = pd.concat([top, other], ignore_index=True)
    figure = px.pie(data, names=spec.x, values=value, labels=_labels(data))
    figure.update_traces(textposition="inside", textinfo="percent+label")
    return figure


def _scatter(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    return px.scatter(
        df, x=spec.x, y=spec.y[0], color=spec.color or None, opacity=0.7, labels=_labels(df)
    )


def _histogram(df: pd.DataFrame, spec: ChartSpec, notes: list[str]) -> go.Figure:
    return px.histogram(df, x=spec.x, color=spec.color or None, nbins=30, labels=_labels(df))


_BUILDERS: dict[str, Callable[[pd.DataFrame, ChartSpec, list[str]], go.Figure]] = {
    "bar": _bar,
    "line": _line,
    "area": _area,
    "pie": _pie,
    "scatter": _scatter,
    "histogram": _histogram,
}
