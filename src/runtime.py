"""실제 의존성 조립: 색인 · MCP 코드 도구 · 웹 검색 · 에이전트 · 그래프 · Tracer.

CLI(cli.py)와 실자료 평가(src/evaluate.py)가 같은 구성을 쓴다.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from src.config import Settings


@dataclass
class Runtime:
    settings: Settings
    index: Any
    code: Any
    web_tool: Any
    agents: Any
    graph: Any
    tracer: Any

    @property
    def web_enabled(self) -> bool:
        return self.web_tool is not None

    async def close(self) -> None:
        await self.code.__aexit__(None, None, None)
        self.tracer.shutdown()


async def build_runtime(settings: Settings) -> Runtime:
    """시작할 때 한 번 만들어 종료까지 재사용한다. 검색 모델(임베딩·BM25·재랭커)도 미리 불러 둔다."""
    from src.agent import build_agents
    from src.graph import build_graph
    from src.guards import make_citation_checker, make_classifier
    from src.mcp_client import CodeTools
    from src.observability import Tracer
    from src.rag import LectureIndex, make_search_tool
    from src.tools import make_web_search_tool

    index = LectureIndex(settings)
    await asyncio.to_thread(index.warm_up)  # 임베딩 모델·BM25·재랭커
    code = await CodeTools(settings.code_root).connect()
    web_tool = make_web_search_tool(settings)
    agents = build_agents(settings, local_tools=[make_search_tool(index), *code.tools], web_tool=web_tool)
    checker = make_citation_checker() if settings.citation_check else None
    graph = build_graph(agents, make_classifier(), settings, citation_checker=checker)
    return Runtime(settings, index, code, web_tool, agents, graph, Tracer(settings))
