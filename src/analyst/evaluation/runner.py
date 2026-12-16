import logging
import time
from collections.abc import Callable

from analyst.agent import create_agent
from analyst.config import Settings
from analyst.data.store import DataStore
from analyst.data.validation import validate_csv
from analyst.errors import AnalystError
from analyst.evaluation.cases import EvalCase
from analyst.evaluation.scoring import CaseResult, score
from analyst.llm.client import ChatModel

log = logging.getLogger(__name__)


def load_sample_store(settings: Settings) -> DataStore:
    store = DataStore(
        max_tables=settings.max_files_per_session,
        max_rows=settings.query_max_rows,
        query_timeout_s=settings.query_timeout_s,
        memory_limit=settings.db_memory_limit,
    )
    for path in sorted(settings.samples_dir.glob("*.csv")):
        store.add_table(validate_csv(path.name, path.read_bytes(), settings.max_upload_bytes))
    return store


def run_case(case: EvalCase, settings: Settings, llm: ChatModel | None = None) -> CaseResult:
    """Run one case in a fresh session so earlier cases cannot influence it."""
    store = load_sample_store(settings)
    try:
        agent = create_agent(store, settings, llm)
        sources = [store.schema_summary(), case.question, *case.setup]
        for question in case.setup:
            sources += [step.output for step in agent.ask(question).steps]
        response = agent.ask(case.question)
        sources += [step.output for step in response.steps]
        return score(case, response, store, sources)
    except AnalystError as e:
        return CaseResult(case_id=case.id, question=case.question, error=str(e))
    finally:
        store.close()


def run_cases(
    cases: list[EvalCase],
    settings: Settings,
    llm: ChatModel | None = None,
    delay_s: float = 0.0,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    results = []
    for i, case in enumerate(cases):
        if i and delay_s:
            time.sleep(delay_s)
        result = run_case(case, settings, llm)
        log.info("eval case", extra={"case": case.id, "passed": result.passed})
        results.append(result)
        if on_result:
            on_result(result)
    return results
