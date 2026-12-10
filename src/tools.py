"""앱 내부 도구: 웹 검색(Tavily).

웹 검색은 기본 미허용이다. 첫 답변(local)에서는 도구 목록에 넣지 않고,
사용자가 답변 후 보완을 원할 때(web)만 에이전트에 넣는다.

가드레일:
    - 검색 도메인은 config.toml의 allowed_domains로 고정한다.
      TavilySearch를 그대로 노출하면 모델이 호출 인자로 include_domains를 바꿀 수 있으므로,
      `query` 하나만 받는 도구로 감싼다.
    - 결과 URL을 허용 도메인으로 한 번 더 걸러낸다.
"""

from __future__ import annotations

import logging
from urllib.parse import urlparse

from langchain_core.tools import BaseTool, tool

from src.config import Settings

logger = logging.getLogger(__name__)

MAX_RESULTS = 5
MAX_CONTENT_CHARS = 1500
NO_RESULT_MESSAGE = "웹에서 관련 내용을 찾지 못했습니다."


def is_allowed_url(url: str, allowed_domains: tuple[str, ...] | list[str]) -> bool:
    """URL 호스트가 허용 도메인과 같거나 그 하위 도메인이면 True."""
    try:
        host = (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    for domain in allowed_domains:
        d = domain.lower().strip().lstrip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


def format_web_results(results: list[dict]) -> str:
    if not results:
        return NO_RESULT_MESSAGE
    # 번호 없이 제목·URL만. 인용 번호는 미들웨어의 [인용 번호] 목록 하나로 통일한다 (src/rag.py format_hits 참고)
    blocks = [f"### {r['title']}\n{r['url']}\n{r['content']}" for r in results]
    return "\n\n---\n\n".join(blocks)


def make_web_search_tool(settings: Settings, client=None) -> BaseTool | None:
    """`web_search` 도구를 만든다. Tavily 키가 없으면 None.

    Args:
        client: 테스트용. `ainvoke({"query": ...})`로 Tavily 형식 응답을 돌려주는 객체.
    """
    if client is None:
        if not settings.web_available:
            return None
        from langchain_tavily import TavilySearch

        client = TavilySearch(
            include_domains=list(settings.allowed_domains),
            max_results=MAX_RESULTS,
            tavily_api_key=settings.tavily_api_key,
        )
    allowed = settings.allowed_domains

    @tool(response_format="content_and_artifact")
    async def web_search(query: str) -> tuple[str, list[dict]]:
        """공식 문서 사이트에서 웹 검색을 한다 (허용된 도메인만).

        직전 답변을 보완·정정할 근거가 필요할 때 사용한다.
        결과의 URL을 답변에 출처로 인용해야 한다.

        Args:
            query: 검색어 (영어 키워드가 공식 문서 검색에 유리하다)
        """
        try:
            response = await client.ainvoke({"query": query})
        except Exception as e:  # noqa: BLE001
            logger.warning("웹 검색 실패: %s", type(e).__name__)
            return f"웹 검색 중 오류가 발생했습니다: {type(e).__name__}", []
        if isinstance(response, dict) and response.get("error"):
            return f"웹 검색 중 오류가 발생했습니다: {response['error']}", []

        raw = response.get("results", []) if isinstance(response, dict) else []
        results = [
            {
                "url": r.get("url", ""),
                "title": r.get("title") or r.get("url", ""),
                "content": (r.get("content") or "")[:MAX_CONTENT_CHARS],
            }
            for r in raw
            if is_allowed_url(r.get("url", ""), allowed)
        ][:MAX_RESULTS]
        return format_web_results(results), results

    return web_search
