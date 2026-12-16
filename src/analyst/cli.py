import argparse
import re
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go

from analyst.agent import (
    AgentResponse,
    AnomalyArtifact,
    ChartArtifact,
    QualityArtifact,
    create_agent,
)
from analyst.config import get_settings
from analyst.data.store import DataStore
from analyst.data.validation import validate_csv
from analyst.errors import AnalystError
from analyst.logging_config import setup_logging

PROJECT_DIR = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_DIR / "data" / "samples"
CHARTS_DIR = PROJECT_DIR / "outputs" / "charts"
HELP = "Commands: /reset clears the conversation, /tables lists tables, /quit exits."


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about CSV files.")
    parser.add_argument("files", nargs="*", type=Path, help="CSV files (default: sample data)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("INFO" if args.verbose else "WARNING", settings.log_json)
    store = DataStore(
        max_tables=settings.max_files_per_session,
        max_rows=settings.query_max_rows,
        query_timeout_s=settings.query_timeout_s,
        memory_limit=settings.db_memory_limit,
    )

    for path in args.files or sorted(SAMPLES_DIR.glob("*.csv")):
        try:
            upload = validate_csv(path.name, path.read_bytes(), settings.max_upload_bytes)
            info = store.add_table(upload)
        except (AnalystError, OSError) as e:
            print(f"Skipped {path.name}: {e}")
            continue
        print(f"Loaded {info.name}: {info.row_count:,} rows, {len(info.columns)} columns")
        for warning in upload.warnings:
            print(f"  ! {warning}")

    try:
        agent = create_agent(store, settings)
    except AnalystError as e:
        raise SystemExit(f"Error: {e}") from e

    print(f"\n{HELP}")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in {"/quit", "/exit"}:
            break
        if question == "/reset":
            agent.reset()
            print("Conversation cleared.")
            continue
        if question == "/tables":
            print(store.schema_summary())
            continue
        try:
            print_response(agent.ask(question))
        except AnalystError as e:
            print(f"Error: {e}")
    store.close()


def print_response(response: AgentResponse) -> None:
    print(f"\nAnalyst:\n{response.answer}\n")
    for i, step in enumerate(response.steps, 1):
        status = "ok" if step.ok else "failed"
        purpose = step.arguments.get("purpose", step.tool)
        print(f"  [{i}] {purpose} ({status})")
        if "sql" in step.arguments:
            for line in step.arguments["sql"].strip().splitlines():
                print(f"      {line}")
        if not step.ok:
            print(f"      -> {step.output}")
    for artifact in response.artifacts:
        print_artifact(artifact)
    if response.self_checked:
        print("  The agent re-checked numbers that were not in any query result.")
    if response.unverified_numbers:
        print(f"  Not found in any query result: {', '.join(response.unverified_numbers)}")
    usage = response.usage
    print(
        f"\n  {usage.calls} LLM call(s), {usage.total_tokens:,} tokens, "
        f"{response.latency_ms / 1000:.1f}s, model: {', '.join(dict.fromkeys(response.models))}"
    )


def print_artifact(artifact: object) -> None:
    if isinstance(artifact, ChartArtifact):
        print(f"  Chart '{artifact.title}' saved to {save_figure(artifact.figure, artifact.title)}")
    elif isinstance(artifact, AnomalyArtifact):
        counts = artifact.df["severity"].value_counts()
        print(
            f"  Anomaly report for {artifact.table}: {counts.get('extreme', 0)} extreme, "
            f"{counts.get('unusual', 0)} unusual"
        )
        if artifact.figure is not None:
            title = f"daily rows in {artifact.table}"
            print(f"  Volume chart saved to {save_figure(artifact.figure, title)}")
    elif isinstance(artifact, QualityArtifact):
        report = artifact.report
        print(
            f"  Quality report: {len(report.issues)} issue(s), {len(report.passed)} check(s) passed"
        )


def save_figure(figure: go.Figure, title: str, directory: Path = CHARTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "chart"
    path = directory / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}.html"
    figure.write_html(path, include_plotlyjs="directory")
    return path


if __name__ == "__main__":
    main()
