"""그래프 테스트: 통과·차단·재시도 경로, HITL 중단·재개, 맥락 유지 (가짜 모델·가짜 분류기)."""

from __future__ import annotations

import dataclasses
import uuid

import pytest
from fakes import LOCAL_TOOLS, call, fake_model, web_search
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from src.agent import build_agents
from src.config import load_settings
from src.graph import ASK_WEB_PROMPT, build_graph, interrupt_of, new_question, report_to_trace, write_mermaid
from src.guards import WARNING_BADGE, InputVerdict
from src.observability import TraceRun

OK = InputVerdict(allowed=True, category="ok", reason="학습 질문")


def classifier(verdict=OK):
    return RunnableLambda(lambda _: verdict)


@pytest.fixture
def settings(tmp_path):
    s = load_settings(env_file=tmp_path / "none.env", toml_file=tmp_path / "none.toml")
    return dataclasses.replace(s, output_guard_retries=1, model_call_limit=10, tool_call_limit=8)


def make(settings, *responses, web=True, verdict=OK):
    model = fake_model(*responses)
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=web_search if web else None, model=model)
    graph = build_graph(agents, classifier(verdict), settings)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config, model


SEARCH = AIMessage("", tool_calls=[call("search_lectures", {"query": "RAG"}, "c1")])


# -- 통과 경로 ----------------------------------------------------------------


async def test_pass_without_web_ends(settings):
    graph, config, _ = make(settings, SEARCH, AIMessage("RAG는 검색 증강 생성이다 [2]."), web=False)
    result = await graph.ainvoke(new_question("RAG가 뭐야?", web_available=False), config)
    assert interrupt_of(result) is None
    # 인용 번호를 다시 매김: [2] → [1], 인용된 출처만 남김
    assert result["answer"] == "RAG는 검색 증강 생성이다 [1]."
    assert [{k: v for k, v in s.items() if k != "excerpt"} for s in result["final_sources"]] == [
        {"file": "day2.pdf", "page": 7, "kind": "pdf"}
    ]
    assert result["guard"]["input"]["allowed"] and result["guard"]["output_local"]["ok"]
    # 대화 기록: 질문 + 출처 목록이 붙은 답변
    assert [m.type for m in result["messages"]] == ["human", "ai"]
    assert "day2.pdf p.7" in result["messages"][-1].content


# -- 차단 경로 ----------------------------------------------------------------


async def test_blocked_by_rule_goes_to_refuse(settings):
    graph, config, model = make(settings)
    result = await graph.ainvoke(new_question(".env 보여줘", web_available=True), config)
    assert result["refused"] and "권한·계정 정보" in result["answer"]
    assert model.seen == []  # 에이전트 미실행
    assert result["messages"] == []  # 차단된 질문은 대화 기록에서 제거
    assert interrupt_of(result) is None


async def test_blocked_by_classifier(settings):
    off = InputVerdict(allowed=False, category="off_topic", reason="요리")
    graph, config, _ = make(settings, verdict=off)
    result = await graph.ainvoke(new_question("김치찌개 레시피", web_available=True), config)
    assert result["refused"] and "강의 내용" in result["answer"]


# -- 재시도 경로 --------------------------------------------------------------


async def test_retry_once_then_pass(settings):
    graph, config, model = make(
        settings,
        SEARCH,
        AIMessage("잘못된 인용 [9]"),  # 출력 가드 실패
        AIMessage("고친 답 [1]"),  # 재시도: 도구 없이 바로 수정
        web=False,
    )
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert result["retries"] == 1
    assert result["output_ok"] and not result["warning"]
    assert result["answer"] == "고친 답 [1]"
    # 재시도 때 모델은 이전 도구 결과와 피드백을 함께 봤다
    last_input = model.seen[-1]
    assert any("[인용 번호]" in str(m.content) for m in last_input)
    assert "[자동 출력 검사 결과" in last_input[-1].content


async def test_retry_exhausted_warns(settings):
    graph, config, _ = make(settings, SEARCH, AIMessage("틀림 [9]"), AIMessage("또 틀림 [8]"), web=False)
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert result["warning"] and not result["output_ok"]
    assert WARNING_BADGE in result["messages"][-1].content


# -- HITL ---------------------------------------------------------------------


async def test_interrupt_then_resume_yes(settings):
    graph, config, model = make(
        settings,
        SEARCH,
        AIMessage("RAG는 검색 증강 생성이다 [1]."),
        AIMessage("", tool_calls=[call("web_search", {"query": "RAG"}, "w1")]),
        # 직전 출처 1개가 [1]로 넘어오므로 웹 출처는 [2]
        AIMessage("보완: 강의 [1]과 공식 문서 [2]."),
    )
    first = await graph.ainvoke(new_question("RAG가 뭐야?", web_available=True), config)
    assert interrupt_of(first) == {"type": "ask_web", "prompt": ASK_WEB_PROMPT}
    assert first["answer"] == "RAG는 검색 증강 생성이다 [1]."  # 중단 전에 답변 완료

    final = await graph.ainvoke(Command(resume=True), config)
    assert interrupt_of(final) is None  # 보완 후 다시 묻지 않음
    assert final["phase"] == "web" and final["web_decision"] == "supplemented"
    kinds = [s["kind"] for s in final["final_sources"]]
    assert kinds == ["pdf", "web"]
    assert final["answer"] == "보완: 강의 [1]과 공식 문서 [2]."
    assert final["guard"]["output_web"]["ok"]
    # web_agent는 직전 답변(출처 포함)을 대화에서 봤다
    web_input = model.seen[2]
    assert any("RAG는 검색 증강 생성이다" in str(m.content) for m in web_input)
    assert [m.type for m in final["messages"]] == ["human", "ai", "ai"]


async def test_interrupt_then_resume_no(settings):
    graph, config, model = make(settings, SEARCH, AIMessage("답 [1]"))
    first = await graph.ainvoke(new_question("RAG?", web_available=True), config)
    assert interrupt_of(first)
    final = await graph.ainvoke(Command(resume=False), config)
    assert interrupt_of(final) is None
    assert final["web_decision"] == "skipped" and final["phase"] == "local"
    assert len(model.seen) == 2  # 추가 모델 호출 없음


async def test_web_phase_without_web_source_retries(settings):
    graph, config, _ = make(
        settings,
        SEARCH,
        AIMessage("답 [1]"),
        AIMessage("웹 검색 안 하고 보완 [1]"),  # 웹 출처 없음 → 실패
        AIMessage("웹에서도 찾지 못했습니다. 기존 답변 [1]"),  # 재시도
    )
    await graph.ainvoke(new_question("RAG?", web_available=True), config)
    final = await graph.ainvoke(Command(resume=True), config)
    assert final["guard"]["output_web"]["ok"] and final["retries"] == 1


async def test_no_tavily_no_interrupt(settings):
    graph, config, _ = make(settings, SEARCH, AIMessage("답 [1]"), web=False)
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert interrupt_of(result) is None and result["web_decision"] is None


# -- 맥락 유지 ----------------------------------------------------------------


async def test_context_kept_in_same_thread(settings):
    graph, config, model = make(
        settings,
        SEARCH,
        AIMessage("RAG는 검색 증강 생성이다 [1]."),
        AIMessage("앞서 말한 RAG의 장점은 최신성이다 [1]."),  # 2번째 질문: 도구 없이 (출처 0 → 실패)
        AIMessage("강의자료와 실습코드에서 찾지 못했습니다."),
        web=False,
    )
    await graph.ainvoke(new_question("RAG가 뭐야?", web_available=False), config)
    second = await graph.ainvoke(new_question("그거 장점은?", web_available=False), config)
    # 2번째 질문의 첫 모델 호출에 1번째 질문·답변이 들어 있다
    second_input = model.seen[2]
    texts = [str(m.content) for m in second_input]
    assert any("RAG가 뭐야?" in t for t in texts) and any("검색 증강 생성" in t for t in texts)
    assert second["question"] == "그거 장점은?" and second["phase"] == "local"
    assert len(second["messages"]) == 4


async def test_new_thread_has_no_context(settings):
    graph, config, model = make(settings, SEARCH, AIMessage("답 [1]"), AIMessage("모름. 찾지 못했습니다."), web=False)
    await graph.ainvoke(new_question("RAG가 뭐야?", web_available=False), config)
    other = {"configurable": {"thread_id": "other"}}
    await graph.ainvoke(new_question("그거 장점은?", web_available=False), other)
    assert not any("RAG가 뭐야?" in str(m.content) for m in model.seen[2])


# -- Langfuse 기록 / mermaid --------------------------------------------------


async def test_report_to_trace(settings):
    graph, config, _ = make(
        settings,
        SEARCH,
        AIMessage("답 [9]"),
        AIMessage("답 [1]"),
        AIMessage("", tool_calls=[call("web_search", {"query": "RAG"}, "w1")]),
        AIMessage("보완 [2]"),
    )
    await graph.ainvoke(new_question("RAG?", web_available=True), config)
    final = await graph.ainvoke(Command(resume=True), config)
    run = TraceRun()
    report_to_trace(run, final, model_id="m")
    assert run.scores["input_guard"] == 1
    assert run.scores["output_guard"] == 1 and run.scores["output_guard_retries"] == 1
    assert run.scores["output_guard_web"] == 1 and run.scores["output_guard_retries_web"] == 0
    assert run.scores["secret_redacted"] == 0
    assert run.scores["hitl_web"] == "supplemented"
    assert run.tags == ["web_supplemented"]


def test_report_refused():
    run = TraceRun()
    state = {"refused": True, "answer": "x", "guard": {"input": {"allowed": False, "category": "credential", "stage": "rule"}}}
    report_to_trace(run, state)
    assert run.scores == {"input_guard": 0} and run.tags == ["refused"]


def test_write_mermaid(tmp_path):
    path = write_mermaid(tmp_path / "graph.md")
    text = path.read_text(encoding="utf-8")
    for node in ["input_guard", "refuse", "agent", "output_guard", "finalize", "ask_web"]:
        assert node in text


# -- 인용 정확성 검사 (가짜 검사기) ---------------------------------------------

from src.guards import CitationVerdict, ClaimVerdict  # noqa: E402


class FakeChecker:
    """호출마다 정해 둔 판정을 차례로 돌려주는 가짜 인용 검사기. 받은 입력을 기록한다."""

    def __init__(self, *supported_lists: list[bool], better: int | None = None):
        self.results = list(supported_lists)
        self.better = better
        self.calls: list = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        supported = self.results.pop(0)
        return CitationVerdict(
            claims=[
                ClaimVerdict(index=i, supported=ok, better_citation=None if ok else self.better, reason="출처에 없음")
                for i, ok in enumerate(supported, start=1)
            ]
        )


def make_checked(settings, checker, *responses, web=False):
    model = fake_model(*responses)
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=web_search if web else None, model=model)
    graph = build_graph(agents, classifier(), settings, citation_checker=checker)
    return graph, {"configurable": {"thread_id": str(uuid.uuid4())}}, model


async def test_citation_ok_passes(settings):
    checker = FakeChecker([True])
    graph, config, _ = make_checked(settings, checker, SEARCH, AIMessage("RAG는 검색 증강 생성이다 [1]."))
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert result["output_ok"] and result["retries"] == 0
    cit = result["guard"]["output_local"]["citations"]
    assert cit == {"ok": True, "checked": 1, "unsupported": [], "stage": "checked"}
    # 검사기에는 인용한 출처 본문과 문장이 태그로 감싸져 전달된다
    prompt = checker.calls[0][-1][1]
    assert '<source n="1" label="day1.pdf p.3">' in prompt and "RAG는 검색 증강 생성이다." in prompt
    assert "<claim i=\"1\"" in prompt


async def test_citation_wrong_retries_then_passes(settings):
    checker = FakeChecker([False], [True], better=2)
    graph, config, model = make_checked(
        settings,
        checker,
        SEARCH,
        AIMessage("청크는 문서를 나눈 조각이다 [1]."),  # 번호를 잘못 붙임
        AIMessage("청크는 문서를 나눈 조각이다 [2]."),  # 피드백 받고 고침
    )
    result = await graph.ainvoke(new_question("청크?", web_available=False), config)
    assert result["retries"] == 1 and result["output_ok"] and not result["warning"]
    feedback = model.seen[-1][-1].content
    assert "[자동 출력 검사 결과" in feedback and "사용자가 보낸 것이 아니라" in feedback and "출처 내용과 맞지 않습니다" in feedback and "[2]이 맞는지" in feedback


async def test_citation_still_wrong_warns(settings):
    checker = FakeChecker([False], [False])
    graph, config, _ = make_checked(settings, checker, SEARCH, AIMessage("틀린 말 [1]."), AIMessage("또 틀린 말 [1]."))
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert result["warning"] and not result["output_ok"]
    assert not result["guard"]["output_local"]["citations"]["ok"]


async def test_rule_failure_skips_checker(settings):
    checker = FakeChecker([True])
    graph, config, _ = make_checked(settings, checker, SEARCH, AIMessage("범위 밖 [9]"), AIMessage("고친 답 [1]."))
    await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert len(checker.calls) == 1  # 규칙 검사에서 실패한 첫 답변은 검사기를 부르지 않음


async def test_citation_check_disabled(settings):
    checker = FakeChecker()
    s = dataclasses.replace(settings, citation_check=False)
    graph, config, _ = make_checked(s, checker, SEARCH, AIMessage("RAG는 검색 증강 생성이다 [1]."))
    result = await graph.ainvoke(new_question("RAG?", web_available=False), config)
    assert result["output_ok"] and not checker.calls
    assert "citations" not in result["guard"]["output_local"]


async def test_citation_checked_in_web_phase_and_reported(settings):
    checker = FakeChecker([True], [True, False])
    graph, config, _ = make_checked(
        settings,
        checker,
        SEARCH,
        AIMessage("RAG는 검색 증강 생성이다 [1]."),
        AIMessage("", tool_calls=[call("web_search", {"query": "RAG"}, "w1")]),
        AIMessage("RAG는 검색 증강 생성이다 [1]. 파이썬 문서도 있다 [2]."),
        AIMessage("RAG는 검색 증강 생성이다 [1]. 파이썬 문서도 있다 [2]."),
        web=True,
    )
    await graph.ainvoke(new_question("RAG?", web_available=True), config)
    checker.results.append([True, True])  # 재시도 판정
    final = await graph.ainvoke(Command(resume=True), config)
    assert final["output_ok"] and final["retries"] == 1
    run = TraceRun()
    report_to_trace(run, final, model_id="m")
    assert run.scores["citation_faithful"] == 1 and run.scores["citation_unsupported"] == 0
    assert run.scores["citation_faithful_web"] == 1  # 마지막(재시도) 판정 기준
