import argparse
import sys
from pathlib import Path

from analyst.config import PROJECT_DIR, get_settings
from analyst.evaluation.cases import DEFAULT_CASES, load_cases
from analyst.evaluation.report import save, summarise
from analyst.evaluation.runner import run_cases
from analyst.evaluation.scoring import CaseResult
from analyst.logging_config import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the analyst against known answers.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--only", nargs="*", help="case ids to run")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between cases")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "eval" / "results")
    parser.add_argument(
        "--min-pass-rate", type=float, default=0.0, help="exit with code 1 below this rate"
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING", settings.log_json)
    cases = load_cases(args.cases, args.only)
    print(f"Running {len(cases)} case(s) with {settings.llm_model}...\n")
    results = run_cases(cases, settings, delay_s=args.delay, on_result=_print_result)

    summary = summarise(results)
    report = save(results, summary, settings.llm_model, args.output)
    rate = summary["cases_passed"] / summary["cases"] if summary["cases"] else 0.0
    print(
        f"\n{summary['cases_passed']}/{summary['cases']} cases passed, "
        f"groundedness {summary['groundedness']:.1%}. Report: {report}"
    )
    if rate < args.min_pass_rate:
        sys.exit(1)


def _print_result(result: CaseResult) -> None:
    status = "PASS" if result.passed else ("ERROR" if result.error else "FAIL")
    failed = [c.name for c in result.checks if not c.passed]
    detail = f" - {result.error}" if result.error else (f" - failed: {failed}" if failed else "")
    print(
        f"  {status:5s} {result.case_id:26s} {result.llm_calls} calls "
        f"{result.latency_ms / 1000:5.1f}s{detail}"
    )


if __name__ == "__main__":
    main()
