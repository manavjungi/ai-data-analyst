from analyst.agent.agent import Agent, AgentResponse, Step
from analyst.agent.tools import (
    AnomalyArtifact,
    ChartArtifact,
    CheckDataQualityTool,
    CreateChartTool,
    DetectAnomaliesTool,
    QualityArtifact,
    QueryArtifact,
    RunSQLTool,
    ToolRegistry,
)
from analyst.config import Settings
from analyst.data.store import DataStore
from analyst.llm.client import ChatModel, LLMClient

__all__ = [
    "Agent",
    "AgentResponse",
    "AnomalyArtifact",
    "ChartArtifact",
    "QualityArtifact",
    "QueryArtifact",
    "Step",
    "create_agent",
]


def create_agent(store: DataStore, settings: Settings, llm: ChatModel | None = None) -> Agent:
    preview_rows = settings.agent_preview_rows
    tools = ToolRegistry(
        [
            RunSQLTool(store, preview_rows=preview_rows),
            CreateChartTool(store, preview_rows=preview_rows),
            DetectAnomaliesTool(store),
            CheckDataQualityTool(store),
        ]
    )
    return Agent(
        store=store,
        llm=llm or LLMClient(settings),
        tools=tools,
        max_steps=settings.agent_max_steps,
        history_turns=settings.agent_history_turns,
        verify_numbers=settings.agent_verify_numbers,
    )
