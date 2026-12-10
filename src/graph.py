"""LangGraph StateGraph: 입력 가드 → 에이전트 → 출력 가드(재시도) → finalize → (HITL) 웹 보완.

    START → input_guard ─(차단)→ refuse → END
                │(통과)
                ▼
              agent ◀──────────────┐ (출력 검사 실패, 재시도 남음)
                ▼                  │
            output_guard ──────────┘
                ▼ (통과 또는 재시도 소진)
             finalize ─(phase=web 또는 웹 불가)→ END
                ▼ (phase=local, 웹 가능)
             ask_web ── interrupt("웹 검색으로 보완할까요?")
                │ 예 → phase=web → agent
                │ 아니오 → END

- 체크포인터(InMemorySaver)가 thread_id별로 대화 맥락과 HITL 중단 지점을 보관한다.
- 그래프는 상태만 계산한다. Langfuse score 기록은 실행 후 `report_to_trace()`가 한다.

사용법:
    python -m src.graph   # docs/graph.md 에 mermaid 그래프 출력
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from src.config import PROJECT_ROOT, Settings
from src.guards import WARNING_BADGE, OutputGuardResult, check_citations, check_input, check_output
from src.middleware import ordered_sources, timing_summary
from src.sources import format_source_list, number_sources

logger = logging.getLogger(__name__)

ASK_WEB_PROMPT = "웹 검색으로 보완할까요? (y/N)"
HISTORY_LIMIT = 10  # 에이전트에 넘길 이전 대화 메시지 수 (질문·답변 5쌍)

WEB_INSTRUCTION = (
    "직전 답변을 허용된 공식 문서 웹 검색(web_search)으로 보완·정정해 최종 답변을 다시 작성해 주세요.\n"
    "직전 답변의 출처는 이번에도 같은 번호({ids})로 인용할 수 있습니다. "
    "웹 검색 결과는 도구 결과의 [인용 번호]로 인용하세요."
)


class QAState(TypedDict, total=False):
    # 대화 기록: 질문(Human)과 최종 답변(AI)만 쌓는다
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    phase: Literal["local", "web"]
    web_available: bool
    # 현재 단계 에이전트의 대화·출처 (재시도 때 이어서 쓴다)
    agent_messages: list[AnyMessage]
    sources: list[dict]
    answer: str
    final_sources: list[dict]
    # {"input": {...}, "output_local": {...}, "output_web": {...}}
    guard: dict
    retries: int
    output_ok: bool
    warning: bool
    refused: bool
    web_decision: str | None  # "supplemented" | "skipped" | None
    timings: list[dict]


def _history(messages: list[AnyMessage]) -> list[AnyMessage]:
    return list(messages[-HISTORY_LIMIT:])


def build_graph(
    agents: Any,
    classifier: Any,
    settings: Settings,
    checkpointer: Any = None,
    citation_checker: Any = None,
):
    """그래프를 만들어 컴파일한다.

    Args:
        agents: src.agent.Agents (phase로 local/web 에이전트 선택)
        classifier: 입력 가드 분류기 (src.guards.make_classifier())
        checkpointer: 기본 InMemorySaver
        citation_checker: 인용 정확성 검사기 (src.guards.make_citation_checker()). None이면 검사하지 않음
    """
    max_retries = settings.output_guard_retries

    # -- 노드 ---------------------------------------------------------------

    async def input_guard(state: QAState) -> dict:
        result = await check_input(state["question"], classifier)
        # 새 질문마다 단계별 값을 초기화한다
        return {
            "phase": "local",
            "retries": 0,
            "agent_messages": [],
            "sources": [],
            "final_sources": [],
            "answer": "",
            "output_ok": False,
            "warning": False,
            "refused": not result.allowed,
            "web_decision": None,
            "timings": [],
            "guard": {
                "input": {
                    "allowed": result.allowed,
                    "category": result.category,
                    "stage": result.stage,
                    "reason": result.reason,
                }
            },
        }

    def refuse(state: QAState) -> dict:
        message = _refusal_message(state)
        # 차단된 질문(주입 시도 등)이 이후 대화 맥락에 남지 않게 지운다
        last = state["messages"][-1] if state.get("messages") else None
        removal = [RemoveMessage(id=last.id)] if isinstance(last, HumanMessage) and last.id else []
        return {"answer": message, "messages": removal}

    async def agent(state: QAState) -> dict:
        phase = state.get("phase", "local")
        runner = agents.for_phase(phase)
        retrying = state.get("retries", 0) > 0 and state.get("agent_messages")
        if retrying:
            feedback = state["guard"][f"output_{phase}"]["feedback"]
            inputs = {"messages": [*state["agent_messages"], HumanMessage(feedback)], "sources": state["sources"]}
        elif phase == "web":
            seeded = state.get("final_sources", [])
            ids = ", ".join(f"[{i}]" for i in range(1, len(seeded) + 1)) or "없음"
            inputs = {
                "messages": [*_history(state["messages"]), HumanMessage(WEB_INSTRUCTION.format(ids=ids))],
                "sources": seeded,
            }
        else:
            inputs = {"messages": _history(state["messages"]), "sources": []}

        result = await runner.ainvoke(inputs)
        last = result["messages"][-1]
        answer = last.text if isinstance(last, AIMessage) else str(last.content)
        return {
            "agent_messages": result["messages"],
            "sources": ordered_sources(result.get("sources", [])),  # i번째 = 인용 번호 [i+1]
            "answer": answer,
            "timings": [*state.get("timings", []), *result.get("timings", [])],
        }

    async def output_guard(state: QAState) -> dict:
        phase = state.get("phase", "local")
        sources = state.get("sources", [])
        # ①② 규칙 검사 (비밀값 마스킹, 인용 번호 범위 등)
        result = check_output(state.get("answer", ""), sources, phase)
        citations = None
        # ③ 규칙 검사를 통과했고 비밀값 마스킹이 없었을 때만 가드 모델로 인용 정확성 검사
        if result.ok and not result.secret_redacted and citation_checker is not None and settings.citation_check:
            citations = await check_citations(
                result.answer, sources, citation_checker, max_claims=settings.citation_max_claims
            )
            if not citations.ok:
                result = OutputGuardResult(ok=False, answer=result.answer, problems=citations.problems)
        retries = state.get("retries", 0)
        record = {
            "ok": result.ok,
            "problems": result.problems,
            "feedback": result.feedback,
            "secret_redacted": result.secret_redacted,
            "retries": retries,
        }
        if citations is not None:
            record["citations"] = citations.record()
        update: dict = {"guard": {**state.get("guard", {}), f"output_{phase}": record}, "output_ok": result.ok}
        if result.ok:
            update["answer"] = result.answer  # 비밀값을 가린 답변
        elif retries < max_retries:
            update["retries"] = retries + 1
        else:
            update["warning"] = True
        return update

    def finalize(state: QAState) -> dict:
        answer, final_sources = number_sources(state.get("answer", ""), state.get("sources", []))
        shown = answer
        if final_sources:
            shown += "\n\n출처:\n" + format_source_list(final_sources)
        if state.get("warning"):
            shown += f"\n\n{WARNING_BADGE}"
        return {"answer": answer, "final_sources": final_sources, "messages": [AIMessage(shown)]}

    def ask_web(state: QAState) -> Command:
        decision = interrupt({"type": "ask_web", "prompt": ASK_WEB_PROMPT})
        if decision:
            return Command(
                goto="agent",
                update={"phase": "web", "retries": 0, "agent_messages": [], "warning": False,
                        "web_decision": "supplemented"},
            )
        return Command(goto=END, update={"web_decision": "skipped"})

    # -- 엣지 ---------------------------------------------------------------

    def after_input(state: QAState) -> str:
        return "refuse" if state.get("refused") else "agent"

    def after_output(state: QAState) -> str:
        if state.get("output_ok") or state.get("warning"):
            return "finalize"
        return "agent"

    def after_finalize(state: QAState) -> str:
        if state.get("phase") == "local" and state.get("web_available"):
            return "ask_web"
        return END

    builder = StateGraph(QAState)
    builder.add_node("input_guard", input_guard)
    builder.add_node("refuse", refuse)
    builder.add_node("agent", agent)
    builder.add_node("output_guard", output_guard)
    builder.add_node("finalize", finalize)
    builder.add_node("ask_web", ask_web, destinations=("agent", END))

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", after_input, ["refuse", "agent"])
    builder.add_edge("refuse", END)
    builder.add_edge("agent", "output_guard")
    builder.add_conditional_edges("output_guard", after_output, ["finalize", "agent"])
    builder.add_conditional_edges("finalize", after_finalize, ["ask_web", END])

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def _refusal_message(state: QAState) -> str:
    from src.guards import REFUSAL_MESSAGES

    info = state.get("guard", {}).get("input", {})
    return REFUSAL_MESSAGES.get(info.get("category", ""), info.get("reason", "답변할 수 없는 질문입니다."))


def new_question(question: str, web_available: bool) -> dict:
    """그래프 입력: 새 질문."""
    return {"question": question, "messages": [HumanMessage(question)], "web_available": web_available}


def interrupt_of(result: dict) -> dict | None:
    """ainvoke 결과에서 HITL 중단 정보를 꺼낸다 (없으면 None)."""
    interrupts = result.get("__interrupt__") or []
    return interrupts[0].value if interrupts else None


# ---------------------------------------------------------------------------
# Langfuse 기록
# ---------------------------------------------------------------------------


def report_to_trace(run: Any, state: dict, model_id: str = "") -> None:
    """질문 1건의 최종 상태를 Langfuse 트레이스에 기록한다 (score·태그·메타데이터).

    scores: input_guard(BOOLEAN), output_guard(BOOLEAN), output_guard_retries(NUMERIC),
            citation_faithful(BOOLEAN), citation_unsupported(NUMERIC) — 인용 검사를 실행한 경우만,
            secret_redacted(BOOLEAN), hitl_web(CATEGORICAL). 웹 단계는 이름 뒤에 _web
    """
    guard = state.get("guard", {})
    info = guard.get("input", {})
    if info:
        run.score("input_guard", bool(info.get("allowed")), comment=f"{info.get('category')}/{info.get('stage')}")
    if state.get("refused"):
        run.add_tags("refused")
        run.update(output=state.get("answer"), metadata={"model": model_id})
        return

    redacted = False
    for phase in ("local", "web"):
        out = guard.get(f"output_{phase}")
        if not out:
            continue
        suffix = "" if phase == "local" else "_web"
        run.score(f"output_guard{suffix}", bool(out["ok"]), comment="; ".join(out["problems"]) or None)
        run.score(f"output_guard_retries{suffix}", out["retries"])
        cit = out.get("citations")
        if cit and cit.get("stage") == "checked":  # 건너뜀·검사 실패(fail-open)는 기록하지 않음
            reasons = "; ".join(u["reason"] for u in cit["unsupported"]) or None
            run.score(f"citation_faithful{suffix}", bool(cit["ok"]), comment=reasons)
            run.score(f"citation_unsupported{suffix}", len(cit["unsupported"]))
        redacted = redacted or out["secret_redacted"]
    run.score("secret_redacted", redacted)

    decision = state.get("web_decision")
    if decision:
        run.score("hitl_web", decision)
    run.add_tags("web_supplemented" if decision == "supplemented" else "local_only")
    run.update(
        output=state.get("answer"),
        metadata={"model": model_id, "sources": len(state.get("final_sources", [])),
                  **timing_summary(state.get("timings", []))},
    )


# ---------------------------------------------------------------------------
# mermaid
# ---------------------------------------------------------------------------


def write_mermaid(path: Path | None = None) -> Path:
    """그래프 구조를 docs/graph.md 에 mermaid로 저장한다 (에이전트 없이 구조만)."""
    from src.config import load_settings

    graph = build_graph(agents=None, classifier=None, settings=load_settings())
    path = path or PROJECT_ROOT / "docs" / "graph.md"
    mermaid = graph.get_graph().draw_mermaid()
    path.write_text(
        "# Q&A 그래프 구조\n\n`python -m src.graph`로 생성 (src/graph.py).\n\n```mermaid\n" + mermaid + "```\n",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    print(f"저장: {write_mermaid()}")
