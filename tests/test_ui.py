import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from analyst.ui.client import AnalystClient, APIError

APP = Path(__file__).resolve().parent.parent / "src" / "analyst" / "ui" / "app.py"


def client_with(handler) -> AnalystClient:
    return AnalystClient("http://api.test", transport=httpx.MockTransport(handler))


def sse(*events: tuple[str, dict]) -> bytes:
    return "".join(f"event: {k}\ndata: {json.dumps(v)}\n\n" for k, v in events).encode()


def test_chat_reports_progress_and_returns_the_result():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/sessions/s1/chat/stream"
        assert json.loads(request.content) == {"question": "Top region?"}
        body = sse(
            ("progress", {"kind": "tool_started", "tool": "run_sql", "detail": "x", "ok": True}),
            ("result", {"answer": "West."}),
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    progress = []
    result = client_with(handler).chat("s1", "Top region?", on_progress=progress.append)
    assert result == {"answer": "West."}
    assert progress[0]["tool"] == "run_sql"


def test_chat_error_events_become_api_errors():
    def handler(request):
        return httpx.Response(200, content=sse(("error", {"error": "rate-limited"})))

    with pytest.raises(APIError, match="rate-limited"):
        client_with(handler).chat("s1", "q")


def test_http_errors_carry_status_and_message():
    def handler(request):
        return httpx.Response(404, json={"error": "Session not found or expired."})

    with pytest.raises(APIError, match="Session not found") as info:
        client_with(handler).get_session("gone")
    assert info.value.status == 404


def test_unreachable_api_gives_a_helpful_message():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(APIError, match="Can't reach the analyst API at http://api.test"):
        client_with(handler).health()


def test_app_shows_an_error_instead_of_crashing_when_the_api_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert "Can't reach the analyst API" in app.error[0].value
