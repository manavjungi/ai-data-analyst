import json
import statistics
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from analyst.evaluation.scoring import CaseResult


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    completed = [r for r in results if r.error is None]
    checks = [c for r in results for c in r.checks]
    claims = sum(len(r.grounding.checked) for r in completed)
    ungrounded = sum(len(r.grounding.ungrounded) for r in completed)
    latencies = sorted(r.latency_ms for r in completed)
    anomaly = [r for r in completed if r.anomaly_recall is not None]
    return {
        "cases": len(results),
        "cases_passed": sum(r.passed for r in results),
        "checks": len(checks),
        "checks_passed": sum(c.passed for c in checks),
        "errors": sum(r.error is not None for r in results),
        "numbers_checked": claims,
        "numbers_ungrounded": ungrounded,
        "groundedness": 1 - ungrounded / claims if claims else 1.0,
        "anomaly_recall": statistics.mean(r.anomaly_recall for r in anomaly) if anomaly else None,
        "anomaly_precision": (
            statistics.mean(r.anomaly_precision for r in anomaly) if anomaly else None
        ),
        "median_latency_ms": statistics.median(latencies) if latencies else 0,
        "p95_latency_ms": latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0,
        "mean_llm_calls": statistics.mean(r.llm_calls for r in completed) if completed else 0,
        "mean_tokens": statistics.mean(r.total_tokens for r in completed) if completed else 0,
        "self_checked": sum(r.self_checked for r in completed),
    }


def to_markdown(results: list[CaseResult], summary: dict[str, Any], model: str) -> str:
    s = summary
    run = f"Run {datetime.now():%Y-%m-%d %H:%M} · model `{model}`"
    cases = f"{s['cases_passed']}/{s['cases']} ({_pct(s['cases_passed'], s['cases'])})"
    checks = f"{s['checks_passed']}/{s['checks']} ({_pct(s['checks_passed'], s['checks'])})"
    lines = [
        "# Evaluation report",
        "",
        f"{run} · {s['cases']} cases on the sample data.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Cases passed | **{cases}** |",
        f"| Checks passed | {checks} |",
        f"| Groundedness (numbers traced to tool results) | {s['groundedness']:.1%} "
        f"of {s['numbers_checked']} numbers |",
    ]
    if s["anomaly_recall"] is not None:
        lines.append(
            f"| Planted anomalies: recall / precision | {s['anomaly_recall']:.0%} / "
            f"{s['anomaly_precision']:.0%} |"
        )
    lines += [
        f"| Latency: median / p95 | {s['median_latency_ms'] / 1000:.1f}s / "
        f"{s['p95_latency_ms'] / 1000:.1f}s |",
        f"| Mean LLM calls / tokens per question | {s['mean_llm_calls']:.1f} / "
        f"{s['mean_tokens']:,.0f} |",
        f"| Answers revised by the number self-check | {s['self_checked']} |",
        "",
        "## Cases",
        "",
        "| Case | Result | Checks | LLM calls | Tokens | Latency | Self-check | Unverified |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        status = "✅ pass" if r.passed else ("⚠️ error" if r.error else "❌ fail")
        passed = sum(c.passed for c in r.checks)
        ungrounded = ", ".join(r.grounding.ungrounded) or "-"
        lines.append(
            f"| `{r.case_id}` | {status} | {passed}/{len(r.checks)} | {r.llm_calls} | "
            f"{r.total_tokens:,} | {r.latency_ms / 1000:.1f}s | "
            f"{'revised' if r.self_checked else '-'} | {ungrounded} |"
        )
    failures = [r for r in results if not r.passed]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            lines.append(f"**`{r.case_id}`**: {r.question}")
            if r.error:
                lines.append(f"- Error: {r.error}")
            for c in r.checks:
                if not c.passed:
                    detail = f" ({c.detail})" if c.detail else ""
                    lines.append(f"- Failed check: {c.name}{detail}")
            lines.append("")
    return "\n".join(lines) + "\n"


def save(results: list[CaseResult], summary: dict[str, Any], model: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "results": [
            {**asdict(r), "passed": r.passed, "groundedness": r.grounding.rate} for r in results
        ],
    }
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    for name in (f"{stamp}.json", "latest.json"):
        (directory / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    report = directory / "latest.md"
    report.write_text(to_markdown(results, summary, model), encoding="utf-8")
    return report


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "n/a"
