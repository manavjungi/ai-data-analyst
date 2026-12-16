from analyst.agent.agent import Agent, AgentResponse, Step
from analyst.agent.tools import QueryArtifact, RunSQLTool, ToolRegistry
from analyst.config import Settings
from analyst.data.store import DataStore
from analyst.llm.client import ChatModel, LLMClient

__all__ = ["Agent", "AgentResponse", "QueryArtifact", "Step", "create_agent"]


def create_agent(store: DataStore, settings: Settings, llm: ChatModel | None = None) -> Agent:
    tools = ToolRegistry([RunSQLTool(store, preview_rows=settings.agent_preview_rows)])
    return Agent(
        store=store,
        llm=llm or LLMClient(settings),
        tools=tools,
        max_steps=settings.agent_max_steps,
        history_turns=settings.agent_history_turns,
    )
