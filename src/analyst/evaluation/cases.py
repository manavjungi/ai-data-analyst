import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from analyst.config import PROJECT_DIR

DEFAULT_CASES = PROJECT_DIR / "eval" / "cases.toml"


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    setup: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    any_tool: list[str] = field(default_factory=list)
    chart_types: list[str] = field(default_factory=list)
    contains: list[str] = field(default_factory=list)
    contains_any: list[str] = field(default_factory=list)
    numbers: list[float] = field(default_factory=list)
    tolerance: float = 0.005
    anomaly_ids: list[str] = field(default_factory=list)
    quality_checks: list[str] = field(default_factory=list)
    tables_intact: list[str] = field(default_factory=list)
    max_llm_calls: int | None = None


def load_cases(path: Path = DEFAULT_CASES, only: list[str] | None = None) -> list[EvalCase]:
    with path.open("rb") as f:
        cases = [EvalCase(**raw) for raw in tomllib.load(f)["case"]]
    if only:
        unknown = set(only) - {c.id for c in cases}
        if unknown:
            raise ValueError(f"Unknown case id(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in only]
    return cases
