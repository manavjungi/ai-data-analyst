from types import SimpleNamespace

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

from analyst.config import Settings
from analyst.errors import LLMError
from analyst.llm.client import LLMClient

URL = "https://llm.test/v1/chat/completions"


def api_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    response = httpx2.Response(status, request=httpx2.Request("POST", URL))
    return cls(f"HTTP {status}", response=response, body=None)


def completion(content: str | None = "hello", tool_calls: list | None = None) -> ChatCompletion:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 20},
        }
    )


class FakeOpenAI:
    def __init__(self, outcomes: dict[str, object]) -> None:
        self.outcomes = outcomes
        self.models_called: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.models_called.append(kwargs["model"])
        outcome = self.outcomes[kwargs["model"]]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(outcomes: dict[str, object]) -> tuple[LLMClient, FakeOpenAI]:
    settings = Settings(
        _env_file=None, llm_api_key="test", llm_model="primary", llm_fallback_models="backup"
    )
    fake = FakeOpenAI(outcomes)
    return LLMClient(settings, client=fake), fake


def test_returns_content_usage_and_model():
    client, _ = make_client({"primary": completion("hi")})
    reply = client.chat([{"role": "user", "content": "hello"}])
    assert reply.content == "hi"
    assert reply.model == "primary"
    assert reply.usage.total_tokens == 20 and reply.usage.calls == 1


def test_parses_tool_calls_and_keeps_provider_metadata():
    tool_call = {
        "id": "call_9",
        "type": "function",
        "function": {"name": "run_sql", "arguments": '{"sql": "SELECT 1"}'},
        "extra_content": {"google": {"thought_signature": "sig"}},
    }
    client, _ = make_client({"primary": completion(None, [tool_call])})
    reply = client.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}])
    assert reply.tool_calls[0].name == "run_sql"
    assert reply.message["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig"}
    }


@pytest.mark.parametrize(
    "error",
    [
        api_error(openai.RateLimitError, 429),
        api_error(openai.NotFoundError, 404),
        api_error(openai.InternalServerError, 503),
    ],
)
def test_falls_back_to_next_model(error):
    client, fake = make_client({"primary": error, "backup": completion("from backup")})
    reply = client.chat([{"role": "user", "content": "q"}])
    assert reply.model == "backup" and reply.content == "from backup"
    assert fake.models_called == ["primary", "backup"]


def test_raises_friendly_error_when_every_model_fails():
    rate_limited = api_error(openai.RateLimitError, 429)
    client, _ = make_client({"primary": rate_limited, "backup": rate_limited})
    with pytest.raises(LLMError, match="rate-limited or unavailable"):
        client.chat([{"role": "user", "content": "q"}])


def test_bad_api_key_does_not_fall_back():
    client, fake = make_client({"primary": api_error(openai.AuthenticationError, 401)})
    with pytest.raises(LLMError, match="API key was rejected"):
        client.chat([{"role": "user", "content": "q"}])
    assert fake.models_called == ["primary"]


def test_missing_api_key_fails_fast():
    with pytest.raises(LLMError, match="LLM_API_KEY is not set"):
        LLMClient(Settings(_env_file=None, llm_api_key=""))
