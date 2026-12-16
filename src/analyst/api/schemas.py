from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class ColumnOut(BaseModel):
    name: str
    dtype: str
    null_pct: float


class TableOut(BaseModel):
    name: str
    source_file: str
    row_count: int
    columns: list[ColumnOut]


class SessionOut(BaseModel):
    session_id: str
    tables: list[TableOut]
    history_messages: int


class FileLoaded(BaseModel):
    filename: str
    table: TableOut
    warnings: list[str]


class FileRejected(BaseModel):
    filename: str
    error: str


class UploadOut(BaseModel):
    loaded: list[FileLoaded]
    rejected: list[FileRejected]
    tables: list[TableOut]


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class DataOut(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    total_rows: int
    truncated: bool


class StepOut(BaseModel):
    tool: str
    purpose: str
    ok: bool
    sql: str | None = None
    error: str | None = None


class QueryOut(BaseModel):
    type: Literal["query"] = "query"
    sql: str
    purpose: str
    data: DataOut


class ChartOut(BaseModel):
    type: Literal["chart"] = "chart"
    sql: str
    purpose: str
    title: str
    chart_type: str
    figure: dict[str, Any]
    data: DataOut


class AnomaliesOut(BaseModel):
    type: Literal["anomalies"] = "anomalies"
    table: str
    extreme: int
    unusual: int
    baselines: dict[str, str]
    data: DataOut
    figure: dict[str, Any] | None = None


class QualityOut(BaseModel):
    type: Literal["quality"] = "quality"
    issues: DataOut
    passed: list[str]


Artifact = Annotated[QueryOut | ChartOut | AnomaliesOut | QualityOut, Field(discriminator="type")]


class UsageOut(BaseModel):
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatOut(BaseModel):
    answer: str
    steps: list[StepOut]
    artifacts: list[Artifact]
    usage: UsageOut
    models: list[str]
    latency_ms: int
    unverified_numbers: list[str] = []
    self_checked: bool = False


class HealthOut(BaseModel):
    status: str
    model: str
    sessions: int


class ErrorOut(BaseModel):
    error: str
    request_id: str | None = None
