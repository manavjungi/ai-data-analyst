import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from analyst.errors import AnalystError
from analyst.llm.client import ToolCall

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolResult:
    content: str
    ok: bool = True
    artifact: Any = None


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    args_model: ClassVar[type[BaseModel]]

    @abstractmethod
    def run(self, args: BaseModel) -> ToolResult: ...

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _strip_titles(self.args_model.model_json_schema()),
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    @property
    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        """Run a tool call. Failures come back as results so the LLM can correct itself."""
        tool = self._tools.get(call.name)
        if tool is None:
            return error_result(f"Unknown tool '{call.name}'. Available: {', '.join(self._tools)}.")
        try:
            args = tool.args_model.model_validate(json.loads(call.arguments or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return error_result(f"Invalid arguments for {call.name}: {e}")
        try:
            return tool.run(args)
        except AnalystError as e:
            log.info("tool error", extra={"tool": call.name, "error": str(e)})
            return error_result(str(e))


def error_result(message: str) -> ToolResult:
    return ToolResult(content=f"Error: {message}", ok=False)


def _strip_titles(schema: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in cleaned:
        cleaned["properties"] = {k: _strip_titles(v) for k, v in cleaned["properties"].items()}
    return cleaned
