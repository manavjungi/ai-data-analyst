import json
import os
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.io as pio
import streamlit as st

from analyst.ui.client import AnalystClient, APIError

API_URL = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = [
    (":material/leaderboard:", "Which region generated the highest revenue?"),
    (":material/show_chart:", "Show monthly sales trends."),
    (":material/trending_down:", "Which products are underperforming?"),
    (":material/groups:", "What are the top five customers?"),
    (":material/crisis_alert:", "Detect anomalies in the dataset."),
    (":material/fact_check:", "Check the data quality of these files."),
]
TOOL_LABELS = {
    "run_sql": "Running SQL",
    "create_chart": "Building a chart",
    "detect_anomalies": "Detecting anomalies",
    "check_data_quality": "Checking data quality",
}
AVATARS = {"user": ":material/person:", "assistant": ":material/insights:"}
CAPABILITIES = ["Plain-English questions", "SQL", "Charts", "Anomalies", "Data quality"]
LOGO = '<div class="bars"><i></i><i></i><i></i></div>'
STYLES = """
<style>
.hero {
  position: relative; overflow: hidden; border-radius: 18px; padding: 1.5rem 1.75rem;
  margin-bottom: 1.25rem; color: #fff;
  background:
    radial-gradient(circle at 88% 15%, rgba(255,255,255,.20), transparent 42%),
    radial-gradient(circle at 70% 120%, rgba(34,211,238,.35), transparent 45%),
    linear-gradient(120deg, #4338ca 0%, #6d28d9 55%, #0e7490 100%);
  box-shadow: 0 14px 34px -16px rgba(67,56,202,.65);
}
.hero-row { display: flex; gap: 1rem; align-items: center; }
.hero-logo {
  flex: none; width: 52px; height: 52px; border-radius: 14px; display: grid; place-items: center;
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
}
.hero-title { font-size: 1.85rem; font-weight: 750; letter-spacing: -.01em; line-height: 1.15; }
.hero-sub { margin-top: .3rem; font-size: 1rem; opacity: .92; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1rem; }
.chip {
  font-size: .78rem; font-weight: 600; padding: .22rem .7rem; border-radius: 999px;
  background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.3);
}
.kpis {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem;
  margin-bottom: 1.1rem;
}
.kpi {
  --accent: #6366f1; position: relative; overflow: hidden; border-radius: 14px;
  padding: .8rem 1rem .8rem 1.15rem;
  background: color-mix(in srgb, var(--accent) 10%, transparent);
  border: 1px solid color-mix(in srgb, var(--accent) 32%, transparent);
}
.kpi::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: var(--accent);
}
.kpi-label {
  font-size: .72rem; font-weight: 650; text-transform: uppercase; letter-spacing: .07em;
  opacity: .72;
}
.kpi-value { font-size: 1.55rem; font-weight: 700; line-height: 1.25; }
.brand { display: flex; gap: .7rem; align-items: center; margin: -1.25rem 0 1rem; }
.brand-logo {
  flex: none; width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
  background: linear-gradient(135deg, #6366f1, #7c3aed 60%, #0891b2);
}
.bars { display: flex; align-items: flex-end; gap: 3px; height: 22px; }
.bars i { display: block; width: 5px; border-radius: 2px; background: #fff; }
.bars i:nth-child(1) { height: 45%; opacity: .7; }
.bars i:nth-child(2) { height: 72%; opacity: .85; }
.bars i:nth-child(3) { height: 100%; }
.brand .bars { height: 18px; gap: 2px; }
.brand .bars i { width: 4px; }
.brand-name { font-weight: 700; font-size: 1.05rem; line-height: 1.15; }
.brand-tag { font-size: .78rem; opacity: .65; }
@media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
"""


@st.cache_resource
def get_client() -> AnalystClient:
    return AnalystClient(API_URL)


@st.cache_data(ttl=60, show_spinner=False)
def api_model() -> str | None:
    try:
        return get_client().health()["model"]
    except APIError:
        return None


def main() -> None:
    st.set_page_config(page_title="AI Data Analyst", page_icon=":material/insights:", layout="wide")
    st.html(STYLES)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("notices", [])
    st.session_state.setdefault("uploader_key", 0)
    client = get_client()

    try:
        session = ensure_session(client)
    except APIError as e:
        render_hero()
        st.error(str(e), icon=":material/cloud_off:")
        st.stop()

    render_sidebar(client, session)
    render_main(client, session)


def ensure_session(client: AnalystClient) -> dict[str, Any]:
    session_id = st.session_state.get("session_id")
    if session_id:
        try:
            return client.get_session(session_id)
        except APIError as e:
            if e.status != 404:
                raise
            st.session_state.messages = []
            st.session_state.notices.append(
                ("warning", "Your session expired, so a new one began.")
            )
    session = client.create_session()
    st.session_state.session_id = session["session_id"]
    return session


def render_sidebar(client: AnalystClient, session: dict[str, Any]) -> None:
    session_id = session["session_id"]
    with st.sidebar:
        st.html(
            f'<div class="brand"><div class="brand-logo">{LOGO}</div><div>'
            '<div class="brand-name">AI Data Analyst</div>'
            '<div class="brand-tag">Ask your data anything</div></div></div>'
        )
        st.subheader(":material/database: Data", divider="violet")
        files = st.file_uploader(
            "Upload CSV files",
            type=["csv"],
            accept_multiple_files=True,
            key=f"uploader-{st.session_state.uploader_key}",
        )
        if files and st.button(
            "Load files", type="primary", icon=":material/upload_file:", width="stretch"
        ):
            run_upload(lambda: client.upload(session_id, [(f.name, f.getvalue()) for f in files]))
        if st.button("Use sample data", icon=":material/dataset:", width="stretch"):
            run_upload(lambda: client.load_samples(session_id))

        for kind, text in st.session_state.notices:
            getattr(st, kind)(text)
        st.session_state.notices = []

        for table in session["tables"]:
            label = f"{table['name']} · {table['row_count']:,} rows × {len(table['columns'])} cols"
            with st.expander(label, icon=":material/table_chart:"):
                columns = pd.DataFrame(table["columns"]).rename(
                    columns={"name": "Column", "dtype": "Type", "null_pct": "% empty"}
                )
                st.dataframe(columns, hide_index=True, width="stretch")
                if st.button(
                    "Remove table", key=f"remove-{table['name']}", icon=":material/delete:"
                ):
                    guarded(lambda name=table["name"]: client.delete_table(session_id, name))
                    st.rerun()

        st.subheader(":material/forum: Conversation", divider="violet")
        if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
            guarded(lambda: client.reset(session_id))
            st.session_state.messages = []
            st.rerun()
        if st.session_state.messages:
            st.download_button(
                "Export as Markdown",
                data=export_markdown(st.session_state.messages),
                file_name=f"analysis-{datetime.now():%Y%m%d-%H%M}.md",
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
            )
        st.space("small")
        model = api_model()
        if model:
            st.markdown(f":green-badge[:material/check_circle: API connected] :gray-badge[{model}]")
        else:
            st.markdown(":red-badge[:material/error: API unreachable]")


def run_upload(action) -> None:
    result = guarded(action)
    if result is None:
        return
    for loaded in result["loaded"]:
        table = loaded["table"]
        text = (
            f"Loaded **{loaded['filename']}** as `{table['name']}` ({table['row_count']:,} rows)."
        )
        text += "".join(f"\n- {warning}" for warning in loaded["warnings"])
        st.session_state.notices.append(("success", text))
    for rejected in result["rejected"]:
        st.session_state.notices.append(("error", f"{rejected['filename']}: {rejected['error']}"))
    st.session_state.uploader_key += 1
    st.rerun()


def guarded(action):
    try:
        return action()
    except APIError as e:
        st.session_state.notices.append(("error", str(e)))
        return None


def render_hero() -> None:
    chips = "".join(f'<span class="chip">{name}</span>' for name in CAPABILITIES)
    st.html(
        f'<div class="hero"><div class="hero-row"><div class="hero-logo">{LOGO}</div><div>'
        '<div class="hero-title">AI Data Analyst</div>'
        '<div class="hero-sub">Ask questions about your CSV files in plain English. '
        "Every answer shows the exact queries behind it.</div></div></div>"
        f'<div class="chips">{chips}</div></div>'
    )


def render_kpis(session: dict[str, Any]) -> None:
    tables = session["tables"]
    questions = sum(1 for m in st.session_state.messages if m["role"] == "user")
    cards = [
        ("Tables", len(tables), "#6366f1"),
        ("Rows", sum(t["row_count"] for t in tables), "#0ea5e9"),
        ("Columns", sum(len(t["columns"]) for t in tables), "#10b981"),
        ("Questions asked", questions, "#f59e0b"),
    ]
    html = "".join(
        f'<div class="kpi" style="--accent:{color}"><div class="kpi-label">{name}</div>'
        f'<div class="kpi-value">{value:,}</div></div>'
        for name, value, color in cards
    )
    st.html(f'<div class="kpis">{html}</div>')


def render_empty_state(client: AnalystClient, session_id: str) -> None:
    steps = [
        (
            ":material/upload_file:",
            "Add your data",
            "Upload one or more CSV files in the sidebar, or try the sample sales data.",
        ),
        (
            ":material/chat:",
            "Ask in plain English",
            "Revenue by region, monthly trends, top customers, anomalies, data quality.",
        ),
        (
            ":material/fact_check:",
            "Check the work",
            "Every answer lists the SQL it ran and the rows behind each number.",
        ),
    ]
    for column, (icon, title, text) in zip(st.columns(3), steps, strict=True):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            st.caption(text)
    if st.button("Load the sample data", type="primary", icon=":material/dataset:"):
        run_upload(lambda: client.load_samples(session_id))


def render_main(client: AnalystClient, session: dict[str, Any]) -> None:
    render_hero()
    has_data = bool(session["tables"])
    if not has_data:
        render_empty_state(client, session["session_id"])
    else:
        render_kpis(session)

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            if message["role"] == "user":
                st.markdown(message["content"])
            elif "error" in message:
                st.error(message["error"])
            else:
                render_answer(message["content"], index)

    question = st.session_state.pop("pending_question", None)
    if has_data and not st.session_state.messages and question is None:
        st.markdown("**:material/lightbulb: Try one of these**")
        columns = st.columns(2)
        for i, (icon, example) in enumerate(EXAMPLES):
            if columns[i % 2].button(example, key=f"example-{i}", icon=icon, width="stretch"):
                st.session_state.pending_question = example
                st.rerun()

    typed = st.chat_input("Ask a question about your data", disabled=not has_data)
    question = question or typed
    if question:
        ask(client, session["session_id"], question)


def ask(client: AnalystClient, session_id: str, question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.status("Thinking...", expanded=False) as status:
            try:
                result = client.chat(
                    session_id,
                    question,
                    on_progress=lambda e: status.update(label=progress_label(e)),
                )
            except APIError as e:
                status.update(label="Something went wrong", state="error")
                st.session_state.messages.append({"role": "assistant", "error": str(e)})
                st.error(str(e))
                return
            status.update(label=f"Answered in {result['latency_ms'] / 1000:.1f}s", state="complete")
        st.session_state.messages.append({"role": "assistant", "content": result})
        render_answer(result, len(st.session_state.messages) - 1)


def progress_label(event: dict[str, Any]) -> str:
    if event["kind"] == "tool_started":
        label = TOOL_LABELS.get(event["tool"], event["tool"])
        return f"{label}: {event['detail']}" if event["detail"] else f"{label}..."
    if event["kind"] == "tool_finished":
        return "Reading the results..." if event["ok"] else "Fixing a failed step..."
    return f"{event['detail']}..."


def show_figure(spec: dict[str, Any], key: str) -> None:
    figure = pio.from_json(json.dumps(spec))
    figure.update_layout(template="streamlit")
    st.plotly_chart(figure, key=key, width="stretch")


def render_answer(result: dict[str, Any], index: int) -> None:
    st.markdown(result["answer"])
    for i, artifact in enumerate(result["artifacts"]):
        key = f"{index}-{i}"
        if artifact["type"] == "chart":
            show_figure(artifact["figure"], f"chart-{key}")
        elif artifact["type"] == "anomalies":
            render_anomalies(artifact, key)
        elif artifact["type"] == "quality":
            render_quality(artifact)

    steps = result["steps"]
    if steps:
        with st.expander(f"How I got this · {len(steps)} step(s)", icon=":material/manage_search:"):
            queries = iter(a for a in result["artifacts"] if a["type"] in ("query", "chart"))
            for n, step in enumerate(steps, 1):
                icon = (
                    ":green[:material/check_circle:]" if step["ok"] else ":orange[:material/error:]"
                )
                st.markdown(f"{icon} **{n}. {step['purpose'] or step['tool']}** `{step['tool']}`")
                if step["sql"]:
                    st.code(step["sql"], language="sql")
                if step["error"]:
                    st.caption(f"Failed: {step['error']} (the agent corrected this)")
                elif step["tool"] in ("run_sql", "create_chart"):
                    query = next(queries, None)
                    if query:
                        frame = to_frame(query["data"])
                        st.dataframe(frame.head(50), hide_index=True, width="stretch")
                        st.download_button(
                            "Download CSV",
                            frame.to_csv(index=False),
                            file_name=f"result-{key_slug(step['purpose'])}.csv",
                            key=f"csv-{index}-{n}",
                            icon=":material/download:",
                        )

    unverified = result.get("unverified_numbers") or []
    if result.get("self_checked") and not unverified:
        st.markdown(
            ":green-badge[:material/verified: Numbers re-checked against the query results]"
        )
    if unverified:
        st.markdown(
            ":orange-badge[:material/warning: Not found in any query result, so possibly "
            f"calculated by the model: {', '.join(unverified)}]"
        )
    st.markdown(usage_badges(result))


def usage_badges(result: dict[str, Any]) -> str:
    usage = result["usage"]
    return " ".join(
        [
            f":violet-badge[:material/neurology: {usage['llm_calls']} LLM call(s)]",
            f":blue-badge[:material/data_usage: {usage['total_tokens']:,} tokens]",
            f":gray-badge[:material/timer: {result['latency_ms'] / 1000:.1f}s]",
            f":gray-badge[:material/memory: {', '.join(result['models'])}]",
        ]
    )


def render_anomalies(artifact: dict[str, Any], key: str) -> None:
    left, right = st.columns(2)
    left.metric("Extreme anomalies", artifact["extreme"], border=True)
    right.metric("Milder unusual values", artifact["unusual"], border=True)
    if artifact["figure"]:
        show_figure(artifact["figure"], f"volume-{key}")
    st.dataframe(to_frame(artifact["data"]), hide_index=True, width="stretch")


def render_quality(artifact: dict[str, Any]) -> None:
    issues = to_frame(artifact["issues"])
    if issues.empty:
        st.success("No data quality issues found.", icon=":material/verified:")
    else:
        st.dataframe(issues, hide_index=True, width="stretch")
    if artifact["passed"]:
        with st.expander(f"Checks passed ({len(artifact['passed'])})", icon=":material/task_alt:"):
            for check in artifact["passed"]:
                st.markdown(f"- {check}")


def to_frame(data: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(data["rows"], columns=data["columns"])


def key_slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")[:40] or "query"


def export_markdown(messages: list[dict[str, Any]]) -> str:
    lines = [f"# Data analysis export\n\n_Exported {datetime.now():%Y-%m-%d %H:%M}_\n"]
    for message in messages:
        if message["role"] == "user":
            lines.append(f"\n## Q: {message['content']}\n")
        elif "error" in message:
            lines.append(f"_Error: {message['error']}_\n")
        else:
            result = message["content"]
            lines.append(result["answer"] + "\n")
            for step in result["steps"]:
                if step["sql"]:
                    lines.append(f"\n**{step['purpose']}**\n\n```sql\n{step['sql']}\n```\n")
    return "\n".join(lines)


main()
