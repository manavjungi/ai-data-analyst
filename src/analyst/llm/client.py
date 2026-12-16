import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai
from openai import OpenAI

from analyst.config import Settings
from analyst.errors import LLMError

log = logging.getLogger(__name__)

Message = dict[str, Any]

FALLBACK_ERRORS = (openai.RateLimitError, openai.NotFoundError, openai.InternalServerError)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.total_tokens + other.total_tokens,
            self.calls + other.calls,
        )


@dataclass(frozen=True)
class LLMReply:
    content: str | None
    message: Message
    model: str
    usage: Usage
    latency_ms: int
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMReply: ...


class LLMClient:
    """Chat client for any OpenAI-compatible API, with retries and model fallback."""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        if client is None and not settings.llm_api_key.get_secret_value():
            raise LLMError("LLM_API_KEY is not set. Add it to your .env file.")
        self._client = client or OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
        self._models = settings.llm_models
        self._temperature = settings.llm_temperature

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMReply:
        last_error: Exception | None = None
        for model in self._models:
            try:
                return self._complete(model, messages, tools, tool_choice)
            except FALLBACK_ERRORS as e:
                log.warning("model unavailable", extra={"model": model, "status": e.status_code})
                last_error = e
            except openai.AuthenticationError as e:
                raise LLMError("The LLM API key was rejected. Check LLM_API_KEY.") from e
            except openai.APIConnectionError as e:
                raise LLMError("Could not reach the LLM service. Check your connection.") from e
            except openai.APIStatusError as e:
                raise LLMError(f"The LLM service returned an error ({e.status_code}).") from e
        raise LLMError(
            "All configured models are rate-limited or unavailable. Wait a minute and try again."
        ) from last_error

    def _complete(
        self,
        model: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
    ) -> LLMReply:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency_ms = int((time.perf_counter() - start) * 1000)

        if not response.choices:
            raise LLMError("The LLM returned an empty response.")
        message = response.choices[0].message
        usage = _usage(response.usage)
        tool_calls = [
            ToolCall(c.id, c.function.name, c.function.arguments or "{}")
            for c in message.tool_calls or []
        ]
        log.info(
            "llm call",
            extra={
                "model": model,
                "latency_ms": latency_ms,
                "total_tokens": usage.total_tokens,
                "tool_calls": len(tool_calls),
            },
        )
        return LLMReply(
            content=message.content,
            message=message.model_dump(exclude_none=True),
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
        )


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage(calls=1)
    prompt = raw.prompt_tokens or 0
    completion = raw.completion_tokens or 0
    return Usage(prompt, completion, raw.total_tokens or prompt + completion, calls=1)
