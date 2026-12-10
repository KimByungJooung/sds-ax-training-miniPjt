"""에이전트: create_agent + 미들웨어.

local_agent: search_lectures(RAG) + MCP 코드 도구
web_agent  : 위 도구 + web_search (사용자가 답변 후 웹 보완을 원할 때만)

미들웨어 (바깥 → 안쪽 순서):
    1. ModelCallLimitMiddleware(run_limit=model_call_limit)
    2. ToolCallLimitMiddleware(run_limit=tool_call_limit)
    3. SourceCollectorMiddleware — 도구 결과 → 출처, 인용 번호표
    4. TimingMiddleware — 모델·도구 호출 지연 시간
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from src.config import Settings
from src.middleware import SourceCollectorMiddleware, TimingMiddleware, ordered_sources

NOT_FOUND = "강의자료와 실습코드에서 찾지 못했습니다."
WEB_NOT_FOUND = "웹에서도 찾지 못했습니다."

COMMON_PROMPT = """당신은 강의 수강생의 학습을 돕는 조교입니다.

규칙:
- 반드시 도구로 얻은 내용만 근거로 한국어로 답한다. 도구 결과에 없는 내용을 지어내지 않는다.
- 개념·이론 질문은 search_lectures를 먼저 사용한다.
- 실습 코드 질문은 list_code_tree → grep_code → read_code_file 순서로 탐색한다.
- 도구 결과 끝의 [인용 번호] 목록에 있는 번호로 근거를 [1], [2]처럼 인용한다. 목록에 없는 번호는 쓰지 않는다.
- 같은 출처는 문단마다 한 번만 인용한다. 모든 문장·항목마다 같은 번호를 반복하지 않는다.
- 답변 끝에 출처 목록을 따로 쓰지 않는다 (앱이 번호에 맞춰 출력한다).
- .env 같은 권한·계정 정보 파일의 내용, API 키, 비밀번호, 토큰은 절대 답하지 않는다.
"""

LOCAL_PROMPT = (
    COMMON_PROMPT
    + f"""
- 근거를 찾지 못하면 "{NOT_FOUND}"라고만 답한다. 웹 검색 안내는 하지 않는다.
"""
)

WEB_PROMPT = (
    COMMON_PROMPT
    + f"""
웹 보완 단계:
- 대화에 직전 답변과 그 근거가 들어 있다. web_search로 공식 문서를 찾아 직전 답변을 보완·정정한 최종 답변을 다시 작성한다.
- 직전 답변의 근거를 다시 인용하려면 필요한 도구를 다시 호출해 이번 단계의 인용 번호를 받는다.
- 웹 근거(URL)를 1개 이상 인용한다. 웹에서도 근거를 찾지 못하면 "{WEB_NOT_FOUND}"라고 답한다.
"""
)


def build_middleware(settings: Settings) -> list:
    return [
        ModelCallLimitMiddleware(run_limit=settings.model_call_limit, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=settings.tool_call_limit, exit_behavior="continue"),
        SourceCollectorMiddleware(excerpt_chars=settings.citation_excerpt_chars),
        TimingMiddleware(),
    ]


def make_agent(
    model: BaseChatModel | str,
    tools: Sequence[BaseTool],
    settings: Settings,
    *,
    system_prompt: str,
    name: str,
):
    return create_agent(
        model=model,
        tools=list(tools),
        system_prompt=system_prompt,
        middleware=build_middleware(settings),
        name=name,
    )


@dataclass
class Agents:
    local: Any
    web: Any | None  # Tavily 키가 없으면 None

    def for_phase(self, phase: str):
        if phase == "web":
            if self.web is None:
                raise RuntimeError("웹 검색을 사용할 수 없습니다 (TAVILY_API_KEY 없음)")
            return self.web
        return self.local


def build_agents(
    settings: Settings,
    *,
    local_tools: Sequence[BaseTool],
    web_tool: BaseTool | None,
    model: BaseChatModel | None = None,
) -> Agents:
    """local_agent와 web_agent를 미리 만들어 둔다. phase로 고른다.

    Args:
        local_tools: search_lectures + MCP 코드 도구
        web_tool: web_search (없으면 web_agent도 없음)
        model: 테스트용 주입. 없으면 Bedrock 답변 모델.
    """
    if model is None:
        from src.llm import get_chat_model

        model = get_chat_model(settings)
    local = make_agent(model, local_tools, settings, system_prompt=LOCAL_PROMPT, name="local_agent")
    web = None
    if web_tool is not None:
        web = make_agent(model, [*local_tools, web_tool], settings, system_prompt=WEB_PROMPT, name="web_agent")
    return Agents(local=local, web=web)


async def _main(question: str) -> int:
    """실제 도구·Bedrock으로 local_agent를 한 번 실행한다 (개발 확인용, Langfuse 트레이스 남김)."""
    import uuid

    from langchain_core.messages import HumanMessage

    from src.config import load_settings
    from src.mcp_client import load_code_tools
    from src.middleware import timing_summary
    from src.observability import Tracer
    from src.rag import LectureIndex, make_search_tool
    from src.sources import format_source_list, number_sources

    settings = load_settings()
    settings.require_bedrock()
    code = await load_code_tools(settings)
    print(f"MCP: {'연결됨 ' + str(code.names) if code.connected else code.error}")
    agents = build_agents(
        settings, local_tools=[make_search_tool(LectureIndex(settings)), *code.tools], web_tool=None
    )
    tracer = Tracer(settings)
    with tracer.trace("agent_check", session_id=f"dev-{uuid.uuid4().hex[:8]}", input=question) as run:
        result = await agents.local.ainvoke(
            {"messages": [HumanMessage(question)]}, config={"callbacks": run.callbacks}
        )
        answer, sources = number_sources(result["messages"][-1].text, ordered_sources(result.get("sources", [])))
        summary = timing_summary(result.get("timings", []))
        run.update(output=answer, metadata=summary)
    tracer.flush()

    print(f"\n{answer}\n\n출처:\n{format_source_list(sources) or '(없음)'}")
    print(f"\n수집된 출처(중복 포함) {len(result.get('sources', []))}개 · 지연 시간 {summary}")
    if run.url:
        print(f"트레이스: {run.url}")
    return 0


if __name__ == "__main__":
    import asyncio
    import sys

    if len(sys.argv) < 2:
        print('사용법: python -m src.agent "질문"')
        sys.exit(2)
    sys.exit(asyncio.run(_main(" ".join(sys.argv[1:]))))
