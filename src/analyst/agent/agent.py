import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from analyst.agent.grounding import check_grounding
from analyst.agent.prompts import (
    INCOMPLETE_PROMPT,
    STEP_LIMIT_PROMPT,
    VERIFY_PROMPT,
    build_system_prompt,
)
from analyst.agent.tools import ChartArtifact, QueryArtifact, ToolRegistry
from analyst.data.store import DataStore
from analyst.llm.client import ChatModel, LLMReply, Message, Usage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentEvent:
    kind: Literal["thinking", "tool_started", "tool_finished"]
    tool: str = ""
    detail: str = ""
    ok: bool = True


EventHandler = Callable[[AgentEvent], None]


@dataclass(frozen=True)
class Step:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    output: str


@dataclass
class AgentResponse:
    answer: str
    steps: list[Step] = field(default_factory=list)
    artifacts: list[Any] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    models: list[str] = field(default_factory=list)
    latency_ms: int = 0
    unverified_numbers: list[str] = field(default_factory=list)
    self_checked: bool = False

    @property
    def queries(self) -> list[QueryArtifact]:
        return [a for a in self.artifacts if isinstance(a, QueryArtifact)]

    @property
    def charts(self) -> list[ChartArtifact]:
        return [a for a in self.artifacts if isinstance(a, ChartArtifact)]


class Agent:
    """Tool-calling loop: the LLM plans, our tools execute, results go back to the LLM."""

    def __init__(
        self,
        store: DataStore,
        llm: ChatModel,
        tools: ToolRegistry,
        max_steps: int = 8,
        history_turns: int = 10,
        verify_numbers: bool = True,
        verify_steps: int = 3,
    ) -> None:
        self._store = store
        self._llm = llm
        self._tools = tools
        self._max_steps = max_steps
        self._history_turns = history_turns
        self._verify_numbers = verify_numbers
        self._verify_steps = verify_steps
        self._history: list[Message] = []

    @property
    def history(self) -> list[Message]:
        return list(self._history)

    def reset(self) -> None:
        self._history.clear()

    def ask(self, question: str, on_event: EventHandler | None = None) -> AgentResponse:
        """Answer a question. `on_event` receives progress events while the agent works."""
        emit = _safe_handler(on_event)
        start = time.perf_counter()
        response = AgentResponse(answer="")
        messages: list[Message] = [
            {"role": "system", "content": build_system_prompt(self._store.schema_summary())},
            *self._history,
            {"role": "user", "content": question},
        ]

        response.answer = self._run(messages, response, emit, self._max_steps)
        if not response.answer:
            response.answer = self._force_answer(messages, response, STEP_LIMIT_PROMPT)
        elif not _looks_like_answer(response.answer):
            response.answer = self._force_answer(messages, response, INCOMPLETE_PROMPT)

        response.unverified_numbers = self._unverified(question, response)
        if response.unverified_numbers and self._verify_numbers:
            self._self_check(messages, response, emit, question)

        response.latency_ms = int((time.perf_counter() - start) * 1000)
        self._remember(question, response)
        log.info(
            "question answered",
            extra={
                "steps": len(response.steps),
                "failed_steps": sum(not s.ok for s in response.steps),
                "llm_calls": response.usage.calls,
                "total_tokens": response.usage.total_tokens,
                "unverified_numbers": len(response.unverified_numbers),
                "self_checked": response.self_checked,
                "latency_ms": response.latency_ms,
            },
        )
        return response

    def _run(
        self,
        messages: list[Message],
        response: AgentResponse,
        emit: EventHandler,
        steps: int,
        first_label: str = "Planning",
    ) -> str:
        """Let the LLM call tools until it answers. Returns '' if the step budget runs out."""
        for step in range(steps):
            emit(AgentEvent("thinking", detail=first_label if step == 0 else "Reviewing results"))
            reply = self._llm.chat(messages, self._tools.specs)
            self._record(response, reply)
            messages.append(reply.message)
            if not reply.tool_calls:
                return (reply.content or "").strip()
            for call in reply.tool_calls:
                arguments = _parse_arguments(call.arguments)
                emit(AgentEvent("tool_started", call.name, str(arguments.get("purpose", ""))))
                result = self._tools.execute(call)
                emit(AgentEvent("tool_finished", call.name, ok=result.ok))
                response.steps.append(Step(call.name, arguments, result.ok, result.content))
                if result.artifact is not None:
                    response.artifacts.append(result.artifact)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result.content}
                )
        return ""

    def _self_check(
        self,
        messages: list[Message],
        response: AgentResponse,
        emit: EventHandler,
        question: str,
    ) -> None:
        """Give the LLM one chance to recompute numbers that no tool result supports.

        The revision is kept only if it leaves fewer unverified numbers than the original.
        """
        numbers = ", ".join(response.unverified_numbers)
        messages.append({"role": "user", "content": VERIFY_PROMPT.format(numbers=numbers)})
        revised = self._run(
            messages, response, emit, self._verify_steps, first_label="Double-checking numbers"
        )
        if not revised:
            return
        remaining = self._unverified(question, response, revised)
        if len(remaining) < len(response.unverified_numbers):
            response.answer = revised
            response.unverified_numbers = remaining
            response.self_checked = True

    def _unverified(
        self, question: str, response: AgentResponse, answer: str | None = None
    ) -> list[str]:
        sources = [self._store.schema_summary(), question]
        sources += [m["content"] for m in self._history]
        sources += [step.output for step in response.steps]
        return check_grounding(response.answer if answer is None else answer, sources).ungrounded

    def _force_answer(self, messages: list[Message], response: AgentResponse, prompt: str) -> str:
        """Ask for a final answer from the results so far, without further tool calls."""
        messages.append({"role": "user", "content": prompt})
        reply = self._llm.chat(messages, self._tools.specs, tool_choice="none")
        self._record(response, reply)
        return (reply.content or "").strip() or "I couldn't produce an answer. Please rephrase."

    def _remember(self, question: str, response: AgentResponse) -> None:
        content = response.answer
        if response.queries:
            sql = "\n\n".join(f"-- {q.purpose}\n{q.sql}" for q in response.queries)
            content += f"\n\n[SQL executed for this answer]\n{sql}"
        self._history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": content},
        ]
        self._history = self._history[-2 * self._history_turns :] if self._history_turns else []

    @staticmethod
    def _record(response: AgentResponse, reply: LLMReply) -> None:
        response.usage += reply.usage
        response.models.append(reply.model)


def _looks_like_answer(text: str) -> bool:
    """Reject degenerate replies such as a bare number or punctuation."""
    return bool(re.search(r"[A-Za-z]{2,}", text))


def _safe_handler(handler: EventHandler | None) -> EventHandler:
    def emit(event: AgentEvent) -> None:
        if handler is None:
            return
        try:
            handler(event)
        except Exception:
            log.exception("event handler failed")

    return emit


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"raw": raw}
    return parsed if isinstance(parsed, dict) else {"value": parsed}
