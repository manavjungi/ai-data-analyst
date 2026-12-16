import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from analyst.agent import AgentResponse, AnomalyArtifact, ChartArtifact, QualityArtifact
from analyst.agent.tools import QueryArtifact
from analyst.api.schemas import (
    AnomaliesOut,
    Artifact,
    ChartOut,
    ChatOut,
    ColumnOut,
    DataOut,
    QualityOut,
    QueryOut,
    StepOut,
    TableOut,
    UsageOut,
)
from analyst.data.store import TableInfo

MAX_ROWS_RETURNED = 500


def table_out(info: TableInfo) -> TableOut:
    return TableOut(
        name=info.name,
        source_file=info.source_file,
        row_count=info.row_count,
        columns=[ColumnOut(name=c.name, dtype=c.dtype, null_pct=c.null_pct) for c in info.columns],
    )


def data_out(df: pd.DataFrame, truncated: bool = False) -> DataOut:
    payload = json.loads(
        df.head(MAX_ROWS_RETURNED).to_json(orient="split", date_format="iso", index=False)
    )
    return DataOut(
        columns=[str(c) for c in payload["columns"]],
        rows=payload["data"],
        total_rows=len(df),
        truncated=truncated or len(df) > MAX_ROWS_RETURNED,
    )


def figure_out(figure: go.Figure | None) -> dict[str, Any] | None:
    return None if figure is None else json.loads(figure.to_json())


def chat_out(response: AgentResponse) -> ChatOut:
    usage = response.usage
    return ChatOut(
        answer=response.answer,
        steps=[
            StepOut(
                tool=s.tool,
                purpose=str(s.arguments.get("purpose", "")),
                ok=s.ok,
                sql=s.arguments.get("sql"),
                error=None if s.ok else s.output.removeprefix("Error: "),
            )
            for s in response.steps
        ],
        artifacts=[a for a in map(artifact_out, response.artifacts) if a is not None],
        usage=UsageOut(
            llm_calls=usage.calls,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        ),
        models=list(dict.fromkeys(response.models)),
        latency_ms=response.latency_ms,
        unverified_numbers=response.unverified_numbers,
        self_checked=response.self_checked,
    )


def artifact_out(artifact: object) -> Artifact | None:
    if isinstance(artifact, ChartArtifact):
        return ChartOut(
            sql=artifact.sql,
            purpose=artifact.purpose,
            title=artifact.title,
            chart_type=artifact.chart_type,
            figure=figure_out(artifact.figure),
            data=data_out(artifact.df, artifact.truncated),
        )
    if isinstance(artifact, QueryArtifact):
        return QueryOut(
            sql=artifact.sql,
            purpose=artifact.purpose,
            data=data_out(artifact.df, artifact.truncated),
        )
    if isinstance(artifact, AnomalyArtifact):
        severity = artifact.df["severity"].value_counts()
        return AnomaliesOut(
            table=artifact.table,
            extreme=int(severity.get("extreme", 0)),
            unusual=int(severity.get("unusual", 0)),
            baselines=artifact.report.baselines,
            data=data_out(artifact.df),
            figure=figure_out(artifact.figure),
        )
    if isinstance(artifact, QualityArtifact):
        return QualityOut(issues=data_out(artifact.df), passed=artifact.report.passed)
    return None
