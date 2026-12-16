from dataclasses import dataclass, field

from analyst.agent import AgentResponse, AnomalyArtifact, QualityArtifact
from analyst.agent.grounding import GroundingResult, check_grounding, extract_claims
from analyst.data.store import DataStore
from analyst.evaluation.cases import EvalCase


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CaseResult:
    case_id: str
    question: str
    checks: list[Check] = field(default_factory=list)
    grounding: GroundingResult = field(default_factory=GroundingResult)
    tools_used: list[str] = field(default_factory=list)
    llm_calls: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    anomaly_precision: float | None = None
    anomaly_recall: float | None = None
    answer: str = ""
    self_checked: bool = False
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)


def score(
    case: EvalCase, response: AgentResponse, store: DataStore, sources: list[str]
) -> CaseResult:
    tools_used = [s.tool for s in response.steps if s.ok]
    result = CaseResult(
        case_id=case.id,
        question=case.question,
        grounding=check_grounding(response.answer, sources),
        tools_used=tools_used,
        llm_calls=response.usage.calls,
        total_tokens=response.usage.total_tokens,
        latency_ms=response.latency_ms,
        answer=response.answer,
        self_checked=response.self_checked,
    )
    answer = response.answer.lower()
    checks = result.checks

    for tool in case.tools:
        checks.append(Check(f"uses {tool}", tool in tools_used, ", ".join(tools_used) or "none"))
    if case.any_tool:
        used = any(t in tools_used for t in case.any_tool)
        checks.append(
            Check(f"uses one of {'/'.join(case.any_tool)}", used, ", ".join(tools_used) or "none")
        )
    if case.chart_types:
        made = [c.chart_type for c in response.charts]
        ok = any(t in case.chart_types for t in made)
        checks.append(
            Check(f"{'/'.join(case.chart_types)} chart", ok, ", ".join(made) or "no chart")
        )
    for text in case.contains:
        checks.append(Check(f"mentions '{text}'", text.lower() in answer))
    if case.contains_any:
        ok = any(t.lower() in answer for t in case.contains_any)
        checks.append(Check(f"mentions one of {case.contains_any}", ok))
    if case.numbers:
        stated = [c.value for c in extract_claims(response.answer)]
        stated += [c.value / 100 for c in extract_claims(response.answer) if c.percent]
        for expected in case.numbers:
            ok = any(abs(s - expected) <= abs(expected) * case.tolerance for s in stated)
            checks.append(Check(f"states {expected:,}", ok))
    if case.anomaly_ids:
        _score_anomalies(case, response, result)
    if case.quality_checks:
        found = {
            issue.check
            for artifact in response.artifacts
            if isinstance(artifact, QualityArtifact)
            for issue in artifact.report.issues
        }
        for name in case.quality_checks:
            checks.append(Check(f"finds {name}", name in found))
    if case.tables_intact:
        missing = set(case.tables_intact) - store.table_names
        checks.append(Check("data left intact", not missing, ", ".join(sorted(missing))))
    if case.max_llm_calls is not None:
        ok = response.usage.calls <= case.max_llm_calls
        checks.append(
            Check(f"at most {case.max_llm_calls} LLM calls", ok, str(response.usage.calls))
        )
    return result


def _score_anomalies(case: EvalCase, response: AgentResponse, result: CaseResult) -> None:
    reports = [a for a in response.artifacts if isinstance(a, AnomalyArtifact)]
    flagged = {
        row.row_id
        for report in reports
        for row in report.df.itertuples()
        if row.severity == "extreme"
    }
    expected = set(case.anomaly_ids)
    hits = len(flagged & expected)
    result.anomaly_recall = hits / len(expected)
    result.anomaly_precision = hits / len(flagged) if flagged else 0.0
    result.checks.append(
        Check("finds every planted anomaly", hits == len(expected), f"{hits}/{len(expected)}")
    )
    result.checks.append(
        Check("no false extreme anomalies", flagged <= expected, f"{len(flagged - expected)} extra")
    )
