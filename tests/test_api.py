import json

import pytest
from conftest import SAMPLES
from fakes import FakeLLM, sql_call, text_reply, tool_call
from fastapi.testclient import TestClient

from analyst.api.app import create_app
from analyst.api.sessions import SessionManager
from analyst.config import Settings
from analyst.errors import LLMError, NotFoundError

REVENUE_BY_REGION = "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 2 DESC"


class FailingLLM:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def chat(self, messages, tools=None, tool_choice=None):
        raise self._error


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, llm_api_key="test", log_level="WARNING", **overrides)


def client_for(llm=None, **overrides) -> TestClient:
    app = create_app(settings(**overrides), llm=llm)
    return TestClient(app, raise_server_exceptions=False)


def new_session(client: TestClient, samples: bool = True) -> str:
    session_id = client.post("/sessions").json()["session_id"]
    if samples:
        client.post(f"/sessions/{session_id}/samples")
    return session_id


def test_health_reports_model_and_sessions():
    client = client_for()
    new_session(client, samples=False)
    assert client.get("/health").json() == {
        "status": "ok",
        "model": "gemini-3.5-flash-lite",
        "sessions": 1,
    }


def test_session_lifecycle():
    client = client_for()
    response = client.post("/sessions")
    assert response.status_code == 201
    session_id = response.json()["session_id"]
    assert client.get(f"/sessions/{session_id}").json()["tables"] == []
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    missing = client.get(f"/sessions/{session_id}")
    assert missing.status_code == 404
    assert missing.json()["error"].startswith("Session not found")


def test_sample_data_loads_once():
    client = client_for()
    session_id = new_session(client, samples=False)
    first = client.post(f"/sessions/{session_id}/samples").json()
    second = client.post(f"/sessions/{session_id}/samples").json()
    assert [t["name"] for t in first["tables"]] == ["customers", "products", "sales"]
    assert second["loaded"] == [] and len(second["tables"]) == 3


def test_upload_accepts_good_files_and_rejects_bad_ones_individually():
    client = client_for(max_upload_mb=1)
    session_id = new_session(client, samples=False)
    files = [
        ("files", ("sales.csv", (SAMPLES / "sales.csv").read_bytes(), "text/csv")),
        ("files", ("empty.csv", b"", "text/csv")),
        ("files", ("big.csv", b"a\n" + b"1\n" * 600_000, "text/csv")),
        ("files", ("notes.txt", b"hello", "text/plain")),
    ]
    body = client.post(f"/sessions/{session_id}/files", files=files).json()

    assert [f["filename"] for f in body["loaded"]] == ["sales.csv"]
    assert body["loaded"][0]["table"]["row_count"] == 6899
    assert any("duplicate" in w for w in body["loaded"][0]["warnings"])
    errors = {f["filename"]: f["error"] for f in body["rejected"]}
    assert "is empty" in errors["empty.csv"]
    assert "limit is 1 MB" in errors["big.csv"]
    assert "isn't a .csv" in errors["notes.txt"]


def test_chat_returns_answer_steps_and_query_data():
    llm = FakeLLM([sql_call(REVENUE_BY_REGION, purpose="revenue by region"), text_reply("West.")])
    client = client_for(llm)
    session_id = new_session(client)

    body = client.post(f"/sessions/{session_id}/chat", json={"question": "Top region?"}).json()

    assert body["answer"] == "West."
    assert body["steps"] == [
        {
            "tool": "run_sql",
            "purpose": "revenue by region",
            "ok": True,
            "sql": REVENUE_BY_REGION,
            "error": None,
        }
    ]
    query = body["artifacts"][0]
    assert query["type"] == "query"
    assert query["data"]["columns"] == ["region", "revenue"]
    assert query["data"]["rows"][0][0] == "West"
    assert body["usage"]["llm_calls"] == 2


def test_chat_serialises_charts_and_anomaly_reports():
    chart_args = {
        "sql": REVENUE_BY_REGION,
        "chart_type": "bar",
        "x": "region",
        "y": ["revenue"],
        "title": "Revenue by region",
        "purpose": "compare regions",
    }
    llm = FakeLLM(
        [
            tool_call("create_chart", chart_args, "c1"),
            tool_call("detect_anomalies", {"table": "sales", "purpose": "anomalies"}, "c2"),
            text_reply("Done."),
        ]
    )
    client = client_for(llm)
    session_id = new_session(client)

    artifacts = client.post(f"/sessions/{session_id}/chat", json={"question": "go"}).json()[
        "artifacts"
    ]

    chart, anomalies = artifacts
    assert chart["type"] == "chart" and chart["figure"]["data"][0]["type"] == "bar"
    assert anomalies["type"] == "anomalies"
    assert anomalies["extreme"] == 11
    assert anomalies["baselines"]["unit_price"] == "within each product_id"
    assert anomalies["figure"] is not None


def test_streaming_sends_progress_then_result():
    llm = FakeLLM([sql_call(REVENUE_BY_REGION, purpose="revenue by region"), text_reply("West.")])
    client = client_for(llm)
    session_id = new_session(client)

    with client.stream(
        "POST", f"/sessions/{session_id}/chat/stream", json={"question": "Top region?"}
    ) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.iter_lines())

    kinds = [kind for kind, _ in events]
    assert kinds == ["progress", "progress", "progress", "progress", "result"]
    assert events[1][1] == {
        "kind": "tool_started",
        "tool": "run_sql",
        "detail": "revenue by region",
        "ok": True,
    }
    assert events[-1][1]["answer"] == "West."
    assert client.post(f"/sessions/{session_id}/reset").status_code == 200


def test_streaming_reports_errors_as_events():
    client = client_for(FailingLLM(LLMError("All configured models are rate-limited.")))
    session_id = new_session(client)
    with client.stream("POST", f"/sessions/{session_id}/chat/stream", json={"question": "q"}) as r:
        events = parse_sse(r.iter_lines())
    assert events[-1] == (
        "error",
        {"error": "All configured models are rate-limited.", "type": "LLMError"},
    )


@pytest.mark.parametrize(
    ("llm", "status", "message"),
    [
        (FailingLLM(LLMError("The LLM API key was rejected.")), 502, "API key was rejected"),
        (FailingLLM(RuntimeError("secret internals")), 500, "Unexpected server error."),
    ],
)
def test_chat_errors_map_to_status_codes_without_leaking_internals(llm, status, message):
    client = client_for(llm)
    session_id = new_session(client)
    response = client.post(f"/sessions/{session_id}/chat", json={"question": "q"})
    assert response.status_code == status
    assert message in response.json()["error"]
    assert "secret internals" not in response.text
    assert response.json()["request_id"] == response.headers["x-request-id"]


def test_busy_session_returns_conflict():
    client = client_for(FakeLLM([text_reply("ok")]))
    session_id = new_session(client)
    session = client.app.state.sessions.get(session_id)
    session.acquire()
    try:
        response = client.post(f"/sessions/{session_id}/chat", json={"question": "q"})
    finally:
        session.release()
    assert response.status_code == 409


def test_invalid_requests_are_rejected():
    client = client_for()
    session_id = new_session(client)
    assert client.post(f"/sessions/{session_id}/chat", json={"question": ""}).status_code == 422
    assert client.delete(f"/sessions/{session_id}/tables/nope").status_code == 404
    assert client.delete(f"/sessions/{session_id}/tables/products").status_code == 204


def test_request_id_is_echoed():
    client = client_for()
    assert (
        client.get("/health", headers={"x-request-id": "abc123"}).headers["x-request-id"]
        == "abc123"
    )


def test_sessions_expire_when_idle_and_oldest_is_evicted_at_capacity():
    now = [0.0]
    manager = SessionManager(
        settings(session_ttl_minutes=10, max_sessions=2), llm=FakeLLM([]), clock=lambda: now[0]
    )
    first = manager.create()
    now[0] = 60
    second = manager.create()
    now[0] = 120
    manager.get(first.id)
    manager.create()
    with pytest.raises(NotFoundError):
        manager.get(second.id)

    now[0] = 120 + 11 * 60
    with pytest.raises(NotFoundError):
        manager.get(first.id)
    assert len(manager) == 0


def parse_sse(lines) -> list[tuple[str, dict]]:
    events, kind = [], None
    for line in lines:
        if line.startswith("event: "):
            kind = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((kind, json.loads(line.removeprefix("data: "))))
    return events
