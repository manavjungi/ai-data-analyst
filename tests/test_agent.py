import pytest
from fakes import FakeLLM, sql_call, text_reply, tool_call

from analyst.agent.agent import Agent
from analyst.agent.prompts import STEP_LIMIT_PROMPT
from analyst.agent.tools import (
    AnomalyArtifact,
    CreateChartTool,
    DetectAnomaliesTool,
    RunSQLTool,
    ToolRegistry,
)

REVENUE_BY_REGION = "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 2 DESC"


def make_agent(store, replies, **kwargs) -> tuple[Agent, FakeLLM]:
    llm = FakeLLM(replies)
    agent = Agent(store, llm, ToolRegistry([RunSQLTool(store)]), **kwargs)
    return agent, llm


def test_answers_using_a_query(store):
    agent, llm = make_agent(store, [sql_call(REVENUE_BY_REGION), text_reply("West is highest.")])

    response = agent.ask("Which region has the highest revenue?")

    assert response.answer == "West is highest."
    assert len(response.steps) == 1 and response.steps[0].ok
    assert response.queries[0].df["region"].iloc[0] == "West"
    assert response.usage.calls == 2
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "West" in tool_message["content"]


def test_system_prompt_contains_the_schema(store):
    agent, llm = make_agent(store, [text_reply("ok")])
    agent.ask("hi")
    system = llm.requests[0]["messages"][0]
    assert system["role"] == "system"
    assert "Table sales (6,899 rows" in system["content"]


def test_failed_query_error_is_sent_back_so_the_llm_can_fix_it(store):
    agent, llm = make_agent(
        store,
        [
            sql_call("SELECT revenu FROM sales", call_id="c1"),
            sql_call(REVENUE_BY_REGION, call_id="c2"),
            text_reply("West."),
        ],
    )

    response = agent.ask("Top region?")

    assert [s.ok for s in response.steps] == [False, True]
    error_message = llm.requests[1]["messages"][-1]
    assert error_message["tool_call_id"] == "c1"
    assert error_message["content"].startswith("Error:") and "revenu" in error_message["content"]
    assert response.answer == "West."


def test_destructive_sql_is_blocked_and_data_survives(store):
    agent, _ = make_agent(store, [sql_call("DROP TABLE sales"), text_reply("Refused.")])
    response = agent.ask("Delete the sales table")
    assert not response.steps[0].ok
    assert "sales" in store.table_names


def test_step_limit_forces_a_final_answer_without_tools(store):
    agent, llm = make_agent(
        store,
        [sql_call(REVENUE_BY_REGION), sql_call(REVENUE_BY_REGION), text_reply("Partial answer.")],
        max_steps=2,
    )

    response = agent.ask("Analyse everything")

    assert response.answer == "Partial answer."
    final_request = llm.requests[-1]
    assert final_request["tool_choice"] == "none"
    assert final_request["messages"][-1]["content"] == STEP_LIMIT_PROMPT


def test_follow_up_questions_see_previous_answer_and_sql(store):
    agent, llm = make_agent(
        store,
        [
            sql_call(REVENUE_BY_REGION, purpose="revenue by region"),
            text_reply("West."),
            text_reply("Here is the SQL."),
        ],
    )
    agent.ask("Which region has the highest revenue?")
    agent.ask("Generate SQL for this analysis.")

    messages = llm.requests[-1]["messages"]
    assert messages[1] == {"role": "user", "content": "Which region has the highest revenue?"}
    assert "[SQL executed for this answer]" in messages[2]["content"]
    assert REVENUE_BY_REGION in messages[2]["content"]
    assert messages[-1] == {"role": "user", "content": "Generate SQL for this analysis."}


@pytest.mark.parametrize(("turns", "expected_messages"), [(1, 2), (0, 0)])
def test_history_is_limited_to_recent_turns(store, turns, expected_messages):
    agent, _ = make_agent(
        store, [text_reply("First answer."), text_reply("Second answer.")], history_turns=turns
    )
    agent.ask("first")
    agent.ask("second")
    assert len(agent.history) == expected_messages


def test_reset_clears_history(store):
    agent, _ = make_agent(store, [text_reply("First answer.")])
    agent.ask("first")
    agent.reset()
    assert agent.history == []


def test_chart_requests_produce_a_chart_artifact_and_are_remembered(store):
    llm = FakeLLM(
        [
            tool_call(
                "create_chart",
                {
                    "sql": "SELECT date_trunc('month', order_date) AS month, "
                    "SUM(revenue) AS revenue FROM sales GROUP BY 1",
                    "chart_type": "line",
                    "x": "month",
                    "y": ["revenue"],
                    "title": "Monthly revenue",
                    "purpose": "monthly revenue trend",
                },
            ),
            text_reply("Revenue peaks every December."),
            text_reply("ok"),
        ]
    )
    tools = ToolRegistry([RunSQLTool(store), CreateChartTool(store)])
    agent = Agent(store, llm, tools)

    response = agent.ask("Show monthly sales trends.")
    agent.ask("And the SQL?")

    assert [c.title for c in response.charts] == ["Monthly revenue"]
    assert response.queries == response.charts
    assert "monthly revenue trend" in llm.requests[-1]["messages"][2]["content"]


def test_anomaly_requests_produce_an_anomaly_report(store):
    llm = FakeLLM(
        [
            tool_call("detect_anomalies", {"table": "sales", "purpose": "find anomalies"}),
            text_reply("Found 11 extreme anomalies."),
        ]
    )
    tools = ToolRegistry([RunSQLTool(store), DetectAnomaliesTool(store)])
    response = Agent(store, llm, tools).ask("Detect anomalies in the dataset.")

    assert response.usage.calls == 2
    assert isinstance(response.artifacts[0], AnomalyArtifact)
    assert "Extreme anomalies (11):" in llm.requests[1]["messages"][-1]["content"]


def test_progress_events_are_emitted_and_handler_errors_are_contained(store):
    events = []
    agent, _ = make_agent(
        store, [sql_call(REVENUE_BY_REGION, purpose="by region"), text_reply("ok")]
    )
    response = agent.ask("q", on_event=events.append)
    assert [(e.kind, e.tool, e.detail) for e in events] == [
        ("thinking", "", "Planning"),
        ("tool_started", "run_sql", "by region"),
        ("tool_finished", "run_sql", ""),
        ("thinking", "", "Reviewing results"),
    ]
    assert response.answer == "ok"

    def broken(event):
        raise RuntimeError("boom")

    agent, _ = make_agent(store, [text_reply("still answers")])
    assert agent.ask("q", on_event=broken).answer == "still answers"


def test_unverified_numbers_trigger_one_self_check_that_can_fix_the_answer(store):
    agent, llm = make_agent(
        store,
        [
            sql_call(REVENUE_BY_REGION),
            text_reply("West has $1,257,733.80, about 26.8% more."),
            text_reply("West has $1,257,733.80."),
        ],
    )
    response = agent.ask("Top region?")
    assert response.answer == "West has $1,257,733.80."
    assert response.self_checked and response.unverified_numbers == []
    assert "26.8%" in llm.requests[-1]["messages"][-1]["content"]
    assert agent.history[-1]["content"].startswith("West has $1,257,733.80.")


def test_a_revision_that_is_not_better_is_discarded(store):
    replies = [
        sql_call(REVENUE_BY_REGION),
        text_reply("About 26.8% more."),
        text_reply("About 26.8% more, or $4,716,388.05 in total."),
    ]
    events = []
    response = make_agent(store, replies)[0].ask("Top region?", on_event=events.append)
    assert response.answer == "About 26.8% more."
    assert not response.self_checked
    assert response.unverified_numbers == ["26.8%"]
    assert ("thinking", "Double-checking numbers") in [(e.kind, e.detail) for e in events]


def test_self_check_can_be_disabled(store):
    agent, llm = make_agent(
        store, [sql_call(REVENUE_BY_REGION), text_reply("About 26.8% more.")], verify_numbers=False
    )
    response = agent.ask("Top region?")
    assert not response.self_checked
    assert response.unverified_numbers == ["26.8%"]
    assert len(llm.requests) == 2


def test_degenerate_final_reply_is_replaced_by_a_complete_answer(store):
    agent, llm = make_agent(
        store, [sql_call(REVENUE_BY_REGION), text_reply("5"), text_reply("West leads all regions.")]
    )
    response = agent.ask("Which products are underperforming?")
    assert response.answer == "West leads all regions."
    assert llm.requests[-1]["tool_choice"] == "none"
    assert "incomplete" in llm.requests[-1]["messages"][-1]["content"]
