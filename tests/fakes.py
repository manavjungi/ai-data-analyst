import copy
import json
from typing import Any

from analyst.llm.client import LLMReply, Message, ToolCall, Usage


class FakeLLM:
    """Returns scripted replies in order and records every request it receives."""

    def __init__(self, replies: list[LLMReply]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMReply:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "tools": tools, "tool_choice": tool_choice}
        )
        if not self._replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return self._replies.pop(0)


def sql_call(sql: str, purpose: str = "test query", call_id: str = "call_1") -> LLMReply:
    arguments = json.dumps({"sql": sql, "purpose": purpose})
    return LLMReply(
        content=None,
        message={
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": arguments},
                }
            ],
        },
        model="fake-model",
        usage=Usage(100, 20, 120, 1),
        latency_ms=1,
        tool_calls=[ToolCall(call_id, "run_sql", arguments)],
    )


def text_reply(text: str) -> LLMReply:
    return LLMReply(
        content=text,
        message={"role": "assistant", "content": text},
        model="fake-model",
        usage=Usage(100, 30, 130, 1),
        latency_ms=1,
    )
