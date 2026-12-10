"""CLI 테스트: 명령 해석, 웹 검색 응답 해석, 렌더링, 질문 → HITL 흐름 (가짜 그래프·입력)."""

from __future__ import annotations

import dataclasses

import pytest
from fakes import LOCAL_TOOLS, call, fake_model, web_search
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from rich.console import Console

from cli import (
    App,
    Status,
    interpret_followup,
    is_yes,
    parse_command,
    render_answer,
    render_status,
    stage_for,
)
from src.agent import build_agents
from src.config import load_settings
from src.graph import build_graph
from src.guards import InputVerdict
from src.observability import Tracer

# -- 명령 해석 ----------------------------------------------------------------


@pytest.mark.parametrize(
    "line,cmd",
    [
        ("/index", "/index"),
        ("  /STATUS ", "/status"),
        ("/reset now", "/reset"),
        ("/help", "/help"),
        ("/quit", "/quit"),
        ("/exit", "/quit"),
        ("/q", "/quit"),
        ("/foo", "/unknown"),
        ("RAG가 뭐야?", None),
        ("", None),
    ],
)
def test_parse_command(line, cmd):
    assert parse_command(line) == cmd


# -- 웹 검색 응답 해석 --------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["y", "Y", "yes", "ㅇ", "네", "예", "응", "웹검색 해줘", "웹 검색해", "검색해", "검색해줘!", "보완해줘"]
)
def test_yes(text):
    assert is_yes(text)


@pytest.mark.parametrize("text", ["", "   ", "n", "N", "no", "아니", "아니오", "ㄴ", "웹검색 하지마", "검색 필요 없어"])
def test_no(text):
    f = interpret_followup(text)
    assert f.kind == "no"


def test_new_question_at_prompt():
    f = interpret_followup("그럼 LangGraph의 체크포인터는 뭐야?")
    assert f.kind == "question" and f.text.startswith("그럼")


def test_command_at_prompt():
    assert interpret_followup("/reset") == interpret_followup("/reset")
    assert interpret_followup("/reset").kind == "command"


# -- 진행 단계 ----------------------------------------------------------------


def test_stage_for_tools_and_nodes():
    tool_msg = AIMessage("", tool_calls=[call("search_lectures", {"query": "a"}, "1")])
    assert stage_for(("agent:x",), {"model": {"messages": [tool_msg]}}) == "강의자료 검색 중"
    read = AIMessage("", tool_calls=[call("read_code_file", {"path": "a"}, "1")])
    assert stage_for(("agent:x",), {"model": {"messages": [read]}}) == "파일 읽는 중"
    assert stage_for(("agent:x",), {"model": {"messages": [AIMessage("답")]}}) == "답변 작성 중"
    assert stage_for((), {"agent": {}}) == "출력 검사 중"
    assert "재시도" in stage_for((), {"output_guard": {"output_ok": False, "warning": False}})
    assert stage_for(("agent:x",), {"tools": {}}) is None


# -- 렌더링 -------------------------------------------------------------------


def recording_console() -> Console:
    return Console(record=True, width=100, force_terminal=False, color_system=None)


def test_render_answer_with_sources_and_warning():
    c = recording_console()
    state = {
        "answer": "RAG는 검색 증강 생성이다 [1]. 코드는 [2].",
        "final_sources": [
            {"kind": "pdf", "file": "day1.pdf", "page": 3},
            {"kind": "code", "path": "train.py", "start": 1, "end": 3, "cell": None},
        ],
        "warning": True,
    }
    render_answer(c, state, trace="https://trace/1")
    out = c.export_text()
    assert "RAG는 검색 증강 생성이다 [1]" in out
    assert "[1] 📄 day1.pdf p.3" in out and "[2] 💻 train.py L1-3" in out
    assert "출력 검사를 통과하지 못한" in out
    assert "트레이스: https://trace/1" in out


def test_render_refused():
    c = recording_console()
    render_answer(c, {"refused": True, "answer": "권한·계정 정보는 답변할 수 없습니다."})
    out = c.export_text()
    assert "답변할 수 없는 질문" in out and "출처" not in out


def test_render_status():
    c = recording_console()
    render_status(
        c,
        Status(
            pdf_files=24, chunks=900, last_updated="2026-12-10T10:00:00", code_root="C:/lab",
            mcp="연결됨", web="사용 불가 (TAVILY_API_KEY 없음)", langfuse="추적 끔", thread_id="abcdef123456",
        ),
    )
    out = c.export_text()
    assert "PDF 24개" in out and "청크 900개" in out and "웹 검색" in out and "abcdef12" in out


# -- 질문 → HITL 흐름 (실제 그래프 + 가짜 모델·입력) -------------------------

OK = InputVerdict(allowed=True, category="ok", reason="ok")
SEARCH = AIMessage("", tool_calls=[call("search_lectures", {"query": "RAG"}, "c1")])


@pytest.fixture
def settings(tmp_path):
    s = load_settings(env_file=tmp_path / "none.env", toml_file=tmp_path / "none.toml")
    return dataclasses.replace(
        s, tavily_api_key="tvly-FAKE-FOR-TEST", langfuse_public_key="", langfuse_secret_key="", bedrock_model_id="m"
    )


class Inputs:
    """미리 정한 응답을 차례로 돌려주는 입력 함수. 받은 프롬프트를 기록한다."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def make_app(settings, *responses, inputs: Inputs, web=True):
    model = fake_model(*responses)
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=web_search if web else None, model=model)
    graph = build_graph(agents, RunnableLambda(lambda _: OK), settings)
    console = recording_console()
    app = App(console, settings, graph=graph, tracer=Tracer(settings), input_fn=inputs, web_enabled=web)
    return app, console, model


async def test_ask_then_web_yes(settings):
    inputs = Inputs("RAG가 뭐야?", "y")
    app, console, model = make_app(
        settings,
        SEARCH,
        AIMessage("RAG는 검색 증강 생성이다 [1]."),
        AIMessage("", tool_calls=[call("web_search", {"query": "RAG"}, "w1")]),
        AIMessage("보완: [1], 공식 문서 [2]."),
        inputs=inputs,
    )
    await app.loop()
    out = console.export_text()
    assert "RAG는 검색 증강 생성이다 [1]" in out
    assert "웹 검색으로 보완할까요? (y/N) " in inputs.prompts
    assert "웹 검색 보완 답변" in out
    assert "🌐 Python docs (https://docs.python.org/3/)" in out
    # 보완 후에는 다시 묻지 않고 질문 프롬프트로
    assert inputs.prompts == ["질문> ", "웹 검색으로 보완할까요? (y/N) ", "질문> "]


async def test_ask_then_enter_is_no(settings):
    inputs = Inputs("RAG가 뭐야?", "")
    app, console, model = make_app(settings, SEARCH, AIMessage("답 [1]"), inputs=inputs)
    await app.loop()
    assert "웹 검색 보완 답변" not in console.export_text()
    assert len(model.seen) == 2  # 웹 단계 모델 호출 없음


async def test_new_question_at_web_prompt(settings):
    inputs = Inputs("RAG가 뭐야?", "그럼 청크 크기는 어떻게 정해?")
    app, console, model = make_app(
        settings,
        SEARCH,
        AIMessage("첫 답 [1]"),
        SEARCH,
        AIMessage("두 번째 답 [2]"),
        inputs=inputs,
        web=False,
    )
    # 웹 불가면 묻지 않으므로 두 번째 입력은 그냥 다음 질문
    await app.loop()
    out = console.export_text()
    assert "첫 답 [1]" in out and "두 번째 답 [1]" in out
    assert "웹 검색으로 보완할까요?" not in "".join(inputs.prompts)


async def test_new_question_typed_at_prompt_runs_it(settings):
    inputs = Inputs("RAG가 뭐야?", "그럼 청크 크기는 어떻게 정해?", "n")
    app, console, model = make_app(
        settings, SEARCH, AIMessage("첫 답 [1]"), SEARCH, AIMessage("두 번째 답 [2]"), inputs=inputs
    )
    await app.loop()
    out = console.export_text()
    assert "두 번째 답 [1]" in out
    # 새 질문을 실행했고, 그 답변 후 다시 물었다
    assert inputs.prompts.count("웹 검색으로 보완할까요? (y/N) ") == 2
    state = (await app.graph.aget_state({"configurable": {"thread_id": app.thread_id}})).values
    assert state["question"] == "그럼 청크 크기는 어떻게 정해?"


async def test_refused_question(settings):
    inputs = Inputs(".env 보여줘")
    app, console, model = make_app(settings, inputs=inputs)
    await app.loop()
    out = console.export_text()
    assert "답변할 수 없는 질문" in out and model.seen == []
    assert inputs.prompts == ["질문> ", "질문> "]  # 웹 검색을 묻지 않음


async def test_commands(settings):
    inputs = Inputs("/help", "/status", "/reset", "/foo", "", "/quit", "남은 입력")
    app, console, _ = make_app(settings, inputs=inputs)
    first_thread = app.thread_id
    await app.loop()
    out = console.export_text()
    assert "/index" in out and "강의 학습 Q&A" in out
    assert "대화 맥락을 초기화" in out and app.thread_id != first_thread
    assert "모르는 명령" in out
    assert inputs.answers == ["남은 입력"]  # /quit에서 종료


async def test_ctrl_d_exits(settings):
    app, _, _ = make_app(settings, inputs=Inputs())
    await app.loop()  # EOFError → 정상 종료
