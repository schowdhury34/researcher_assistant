"""Free DuckDuckGo web search fallback tool (used when TAVILY_API_KEY is not set)."""

from typing import Any, Dict, List


class DuckDuckGoSearchTool:
    """Lightweight LangChain-compatible web search tool backed by DuckDuckGo (ddgs)."""

    name: str = "web_search"
    description: str = (
        "Search the web using DuckDuckGo for up-to-date information, papers, and facts. "
        "Input should be a concise search query string."
    )

    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def invoke(self, query: Any) -> List[Dict[str, str]]:
        """Execute a web search and return Tavily-compatible result dicts."""
        query_str = query.get("query", str(query)) if isinstance(query, dict) else str(query)
        from ddgs import DDGS

        raw_results = list(DDGS().text(query_str.strip(), max_results=self.max_results))
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "content": r.get("body", ""),
            }
            for r in raw_results
        ]


def get_duckduckgo_tool(max_results: int = 5) -> DuckDuckGoSearchTool:
    """Return a DuckDuckGo web search tool instance."""
    return DuckDuckGoSearchTool(max_results=max_results)
