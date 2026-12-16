import os

import pytest

from analyst.agent import create_agent
from analyst.config import get_settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real LLM API"
)


def test_answers_highest_revenue_region_against_real_llm(store):
    agent = create_agent(store, get_settings())
    response = agent.ask("Which region generated the highest revenue?")
    assert "West" in response.answer
    assert response.queries
