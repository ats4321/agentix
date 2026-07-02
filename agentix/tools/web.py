"""DuckDuckGo web search — no API key required."""
import httpx
from bs4 import BeautifulSoup

from .base import Tool, register


def web_search(query: str) -> str:
    results = _search_api(query) or _search_html(query)
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results[:5], 1):
        lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
    return "\n".join(lines)


def _search_api(query: str) -> list[dict]:
    resp = httpx.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": "1"},
        timeout=15,
    )
    data = resp.json()
    results: list[dict] = []
    for topic in data.get("RelatedTopics", []):
        if topic.get("FirstURL") and topic.get("Text"):
            results.append(
                {"title": topic["Text"][:80], "url": topic["FirstURL"], "snippet": topic["Text"]}
            )
        # RelatedTopics can nest groups under "Topics"
        for sub in topic.get("Topics", []):
            if sub.get("FirstURL") and sub.get("Text"):
                results.append(
                    {"title": sub["Text"][:80], "url": sub["FirstURL"], "snippet": sub["Text"]}
                )
    return results


def _search_html(query: str) -> list[dict]:
    resp = httpx.get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    soup = BeautifulSoup(resp.text, "html.parser")
    results: list[dict] = []
    for res in soup.select(".result")[:5]:
        title_el = res.select_one(".result__a")
        if not title_el:
            continue
        snippet_el = res.select_one(".result__snippet")
        results.append(
            {
                "title": title_el.get_text(strip=True),
                "url": title_el.get("href", ""),
                "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
            }
        )
    return results


register(
    Tool(
        name="web_search",
        description="Search the web using DuckDuckGo. Returns top 5 results with title, URL, snippet.",
        args_schema={"query": {"type": "string", "description": "The search query"}},
        fn=web_search,
    )
)
