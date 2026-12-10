"""Unit tests for DuckDuckGo fallback web search tool."""

import pytest
from unittest.mock import patch, MagicMock
from research_assistant.tools.web_search import get_duckduckgo_tool
from research_assistant.agents.researcher import ResearchAgent


@pytest.mark.unit
class TestDuckDuckGoFallback:
    """Test DuckDuckGo search tool and ResearchAgent fallback."""

    def test_duckduckgo_tool_returns_normalized_results(self):
        fake_results = [
            {"title": "ReAct Paper", "href": "https://arxiv.org/abs/2210.03629", "body": "Synergizing reasoning and acting."}
        ]
        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.text.return_value = fake_results

        with patch("ddgs.DDGS", return_value=mock_ddgs_instance):
            tool = get_duckduckgo_tool(max_results=3)
            out = tool.invoke("ReAct Yao et al")
            assert len(out) == 1
            assert out[0]["title"] == "ReAct Paper"
            assert out[0]["url"] == "https://arxiv.org/abs/2210.03629"
            assert "Synergizing" in out[0]["content"]

    def test_research_agent_falls_back_to_duckduckgo_without_tavily_key(self, mock_llm, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        agent = ResearchAgent(llm=mock_llm)
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "web_search"
