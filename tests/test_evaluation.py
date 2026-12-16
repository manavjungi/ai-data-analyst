from pathlib import Path

import pytest
from fakes import FakeLLM, sql_call, text_reply, tool_call

from analyst.agent.grounding import check_grounding, extract_claims
from analyst.config import Settings
from analyst.evaluation.cases import DEFAULT_CASES, EvalCase, load_cases
from analyst.evaluation.report import summarise, to_markdown
from analyst.evaluation.runner import run_case

REGION_SQL = "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 2 DESC"


def settings() -> Settings:
    return Settings(
        _env_file=None, llm_api_key="test", log_level="WARNING", agent_verify_numbers=False
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Revenue was $1,257,733.80.", [1257733.80]),
        ("It grew 15.3% to $1.02 million.", [15.3, 1020000.0]),
        ("A decrease of -4.41%.", [-4.41]),
        ("Top 5 customers in 2024 and 2025.", []),
        ("On 2025-07-14 order ORD-002471 and P011 stood out.", []),
        ("From January 1, 2024 to December 31, 2025 and 14 July 2025.", []),
        ("```sql\nSELECT 123456 FROM t\n```\nand `LIMIT 999`", []),
    ],
)
def test_extracts_only_meaningful_numbers(text, expected):
    assert [c.value for c in extract_claims(text)] == pytest.approx(expected)


def test_grounding_accepts_rounded_and_percent_forms_but_flags_mental_maths():
    sources = ["region,revenue\nWest,1257733.8\nNorth,1022477.35", "share\n0.269", "growth 15.34"]
    answer = (
        "West earned $1,257,733.80 (26.9%), North about $1.02 million. Growth was 15.3%. "
        "Without the outlier it would be $629,124.85."
    )
    result = check_grounding(answer, sources)
    assert result.ungrounded == ["$629,124.85"]
    assert result.checked == ["$1,257,733.80", "26.9%", "$1.02 million", "15.3%", "$629,124.85"]
    assert result.rate == pytest.approx(0.8)


def test_answers_without_numbers_are_fully_grounded():
    assert check_grounding("West leads.", []).rate == 1.0


def test_bundled_cases_load_and_have_unique_ids():
    cases = load_cases(DEFAULT_CASES)
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)) >= 12
    with pytest.raises(ValueError, match="Unknown case"):
        load_cases(DEFAULT_CASES, only=["nope"])


def test_passing_case_reports_checks_and_grounding():
    case = EvalCase(
        id="top_region",
        question="Which region generated the highest revenue?",
        any_tool=["run_sql"],
        contains=["West"],
        numbers=[1257733.80],
        max_llm_calls=3,
    )
    llm = FakeLLM([sql_call(REGION_SQL), text_reply("West leads with $1,257,733.80.")])
    result = run_case(case, settings(), llm)
    assert result.passed, result.checks
    assert result.grounding.rate == 1.0
    assert result.llm_calls == 2


def test_failing_case_explains_which_checks_failed():
    case = EvalCase(
        id="x", question="q", tools=["create_chart"], numbers=[999.0], contains=["West"]
    )
    result = run_case(case, settings(), FakeLLM([text_reply("North is $123,456.")]))
    assert not result.passed
    assert {c.name for c in result.checks if not c.passed} == {
        "uses create_chart",
        "states 999.0",
        "mentions 'West'",
    }
    assert result.grounding.ungrounded == ["$123,456"]


def test_anomaly_case_measures_precision_and_recall():
    case = EvalCase(id="a", question="q", anomaly_ids=["ORD-002471", "ORD-999999"])
    llm = FakeLLM(
        [tool_call("detect_anomalies", {"table": "sales", "purpose": "x"}), text_reply("ok")]
    )
    result = run_case(case, settings(), llm)
    assert result.anomaly_recall == 0.5
    assert result.anomaly_precision == pytest.approx(1 / 11)


def test_report_summarises_results():
    llm = FakeLLM([sql_call(REGION_SQL), text_reply("West: $1,257,733.80")])
    results = [run_case(EvalCase(id="ok", question="q", contains=["West"]), settings(), llm)]
    summary = summarise(results)
    assert summary["cases_passed"] == 1 and summary["groundedness"] == 1.0
    markdown = to_markdown(results, summary, "fake-model")
    assert "| `ok` | ✅ pass |" in markdown


def test_cases_file_exists():
    assert Path(DEFAULT_CASES).is_file()
