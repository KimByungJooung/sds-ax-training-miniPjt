"""강의 학습용 Q&A 대화형 CLI (VS Code 터미널).

    python cli.py

질문하면 강의자료(RAG)와 실습코드(MCP)만 근거로 먼저 답하고,
답변 후 "웹 검색으로 보완할까요? (y/N)"를 물어 원할 때만 웹 검색으로 보완한다.
"""

from __future__ import annotations

import asyncio
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ---------------------------------------------------------------------------
# 입력 해석 (순수 함수)
# ---------------------------------------------------------------------------

COMMANDS = {
    "/index": "PDF 강의자료 변경분 색인",
    "/status": "색인·MCP·웹 검색·Langfuse 상태 보기",
    "/reset": "대화 맥락 초기화 (새 thread)",
    "/help": "명령 목록",
    "/quit": "종료 (Ctrl+C, Ctrl+D도 가능)",
}
ALIASES = {"/exit": "/quit", "/q": "/quit", "/h": "/help", "/?": "/help"}


def parse_command(line: str) -> str | None:
    """슬래시 명령이면 정규화된 명령 이름, 아니면 None. 모르는 명령은 '/unknown'."""
    text = line.strip()
    if not text.startswith("/"):
        return None
    cmd = text.split()[0].lower()
    cmd = ALIASES.get(cmd, cmd)
    return cmd if cmd in COMMANDS else "/unknown"


_YES_WORDS = {"y", "yes", "ㅇ", "ㅇㅇ", "네", "넵", "예", "응", "어", "웅", "좋아", "ok", "okay", "go"}
_NO_WORDS = {"", "n", "no", "ㄴ", "ㄴㄴ", "아니", "아니오", "아니요", "노", "괜찮아", "됐어", "skip"}
_YES_PHRASES = re.compile(r"(웹\s*검색|검색\s*해|찾아\s*봐|찾아\s*줘|보완\s*해|보완\s*해\s*줘)")
_NEGATION = re.compile(r"(하지\s*마|말아|안\s*해|필요\s*없|싫|no\b|않)", re.IGNORECASE)


@dataclass(frozen=True)
class FollowUp:
    """답변 후 'y/N' 프롬프트에 대한 응답 해석."""

    kind: str  # "yes" | "no" | "question" | "command"
    text: str = ""


def interpret_followup(text: str) -> FollowUp:
    """웹 검색 보완 프롬프트의 응답을 해석한다.

    - 예: y, yes, ㅇ, 네, 예, 응 … 또는 "웹검색 해줘", "검색해" 같은 표현 (부정 표현이 있으면 제외)
    - 아니오: 엔터, n, 아니 … 와 그 밖의 짧은 입력
    - 새 질문: 그 밖의 문장 (아니오로 재개한 뒤 그 질문을 실행)
    - 명령: /로 시작 (아니오로 재개한 뒤 명령 실행)
    """
    raw = text.strip()
    norm = raw.lower().rstrip(".!? ")
    if norm in _YES_WORDS:
        return FollowUp("yes")
    if norm in _NO_WORDS:
        return FollowUp("no")
    if raw.startswith("/"):
        return FollowUp("command", raw)
    if _YES_PHRASES.search(raw) and not _NEGATION.search(raw):
        return FollowUp("yes")
    if len(raw) >= 5 and not _NEGATION.search(raw):
        return FollowUp("question", raw)
    return FollowUp("no")


def is_yes(text: str) -> bool:
    return interpret_followup(text).kind == "yes"


# ---------------------------------------------------------------------------
# 진행 단계 (스피너 문구)
# ---------------------------------------------------------------------------

TOOL_STAGES = {
    "search_lectures": "강의자료 검색 중",
    "list_code_tree": "실습코드 구조 살펴보는 중",
    "grep_code": "실습코드 검색 중",
    "read_code_file": "파일 읽는 중",
    "web_search": "웹 검색 중",
}
NODE_STAGES = {
    "input_guard": "답변 준비 중",
    "agent": "출력 검사 중",
    "output_guard": "정리 중",
}


def stage_for(namespace: tuple, chunk: dict) -> str | None:
    """astream(subgraphs=True, stream_mode="updates") 이벤트 → 다음에 보여 줄 단계 문구."""
    if not namespace:  # 바깥 그래프 노드가 끝남
        if "output_guard" in chunk:
            update = chunk["output_guard"] or {}
            if not update.get("output_ok") and not update.get("warning"):
                return "답변 다시 작성 중 (출력 검사 재시도)"
        for node, text in NODE_STAGES.items():
            if node in chunk:
                return text
        return None
    if "model" in chunk:  # 에이전트 안: 모델이 부를 도구
        for msg in (chunk["model"] or {}).get("messages", []):
            for tc in getattr(msg, "tool_calls", None) or []:
                if tc["name"] in TOOL_STAGES:
                    return TOOL_STAGES[tc["name"]]
            if not getattr(msg, "tool_calls", None):
                return "답변 작성 중"
    return None


# ---------------------------------------------------------------------------
# 렌더링
# ---------------------------------------------------------------------------

KIND_STYLE = {"pdf": ("📄", "cyan"), "code": ("💻", "green"), "web": ("🌐", "magenta")}


def render_sources(console: Console, sources: list[dict]) -> None:
    from src.sources import label

    if not sources:
        return
    console.print(Text("출처", style="bold"))
    for i, s in enumerate(sources, start=1):
        icon, style = KIND_STYLE.get(s.get("kind", ""), ("•", "white"))
        line = Text(f" [{i}] ", style="bold")
        line.append(f"{icon} {label(s)}", style=style)
        console.print(line)


def render_answer(console: Console, state: dict, *, title: str = "답변", trace: str | None = None) -> None:
    """답변(마크다운) + 출처 목록 + 경고 + 트레이스 링크."""
    from src.guards import WARNING_BADGE

    if state.get("refused"):
        console.print(Panel(state.get("answer", ""), title="답변할 수 없는 질문", border_style="yellow"))
    else:
        console.print(Panel(Markdown(state.get("answer", "")), title=title, border_style="blue"))
        render_sources(console, state.get("final_sources", []))
        if state.get("warning"):
            console.print(Text(WARNING_BADGE, style="bold yellow"))
    if trace:
        console.print(Text(f"트레이스: {trace}", style="dim"))


@dataclass
class Status:
    pdf_files: int
    chunks: int
    last_updated: str | None
    code_root: str | None
    mcp: str
    web: str
    langfuse: str
    thread_id: str


def render_status(console: Console, status: Status) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row(
        "강의자료",
        f"PDF {status.pdf_files}개 · 청크 {status.chunks}개 · 마지막 갱신 {status.last_updated or '-'}",
    )
    table.add_row("실습코드", f"{status.code_root or '(CODE_ROOT 없음)'} · MCP {status.mcp}")
    table.add_row("웹 검색", status.web)
    table.add_row("Langfuse", status.langfuse)
    table.add_row("대화", f"thread {status.thread_id[:8]}")
    console.print(Panel(table, title="강의 학습 Q&A", subtitle="/help 명령 목록", border_style="green"))


def render_help(console: Console) -> None:
    table = Table.grid(padding=(0, 2))
    for cmd, desc in COMMANDS.items():
        table.add_row(Text(cmd, style="bold"), desc)
    console.print(Panel(table, title="명령", border_style="green"))


# ---------------------------------------------------------------------------
# 앱
# ---------------------------------------------------------------------------

InputFn = Callable[[str], Awaitable[str]]


class App:
    """질문 루프. 그래프·Tracer·입력 함수를 주입받아 테스트에서 흉내 낼 수 있다."""

    def __init__(
        self,
        console: Console,
        settings: Any,
        *,
        graph: Any,
        tracer: Any,
        input_fn: InputFn,
        index: Any = None,
        code: Any = None,
        web_enabled: bool = True,
    ):
        self.console = console
        self.settings = settings
        self.graph = graph
        self.tracer = tracer
        self.input_fn = input_fn
        self.index = index
        self.code = code
        self.web_enabled = web_enabled
        self.thread_id = str(uuid.uuid4())
        self.langfuse_status = "확인 전"

    @property
    def web_available(self) -> bool:
        return bool(self.settings.web_available) and self.web_enabled

    def _config(self, run) -> dict:
        return {"configurable": {"thread_id": self.thread_id}, "callbacks": run.callbacks}

    async def _stream(self, payload: Any, config: dict, first_stage: str) -> dict:
        """그래프를 실행하며 스피너로 단계를 보여 주고 최종 상태를 돌려준다."""
        with self.console.status(first_stage, spinner="dots") as status:
            async for namespace, chunk in self.graph.astream(
                payload, config, stream_mode="updates", subgraphs=True
            ):
                stage = stage_for(namespace, chunk)
                if stage:
                    status.update(stage)
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": self.thread_id}})
        values = dict(snapshot.values)
        values["__interrupt__"] = list(snapshot.interrupts)
        return values

    async def ask(self, question: str) -> str | None:
        """질문 1건 = Langfuse 트레이스 1개 (웹 보완 재개 포함).

        Returns:
            y/N 프롬프트에서 사용자가 새 질문이나 명령을 입력했으면 그 입력 (호출자가 이어서 처리)
        """
        from langgraph.types import Command

        from src.graph import new_question, report_to_trace

        carry: str | None = None
        with self.tracer.trace(
            "question",
            session_id=self.thread_id,
            input=question,
            metadata={"model": self.settings.bedrock_model_id},
        ) as run:
            config = self._config(run)
            state = await self._stream(new_question(question, self.web_available), config, "입력 검사 중")
            trace = run.url or run.trace_id
            render_answer(self.console, state, trace=None if state["__interrupt__"] else trace)

            if state["__interrupt__"]:
                prompt = state["__interrupt__"][0].value.get("prompt", "웹 검색으로 보완할까요? (y/N)")
                reply = interpret_followup(await self.input_fn(f"{prompt} "))
                if reply.kind == "yes":
                    state = await self._stream(Command(resume=True), config, "웹 검색 중")
                    render_answer(self.console, state, title="웹 검색 보완 답변", trace=trace)
                else:
                    state = await self._stream(Command(resume=False), config, "정리 중")
                    if trace:
                        self.console.print(Text(f"트레이스: {trace}", style="dim"))
                    if reply.kind in ("question", "command"):
                        carry = reply.text
            report_to_trace(run, state, self.settings.bedrock_model_id)
        self.tracer.flush()
        return carry

    # -- 명령 ---------------------------------------------------------------

    def status(self) -> Status:
        stats = self.index.stats() if self.index else None
        code_root = str(self.settings.code_root) if self.settings.code_root else None
        if self.code is None:
            mcp = "미연결"
        elif self.code.connected:
            mcp = f"연결됨 ({', '.join(self.code.names)})"
        else:
            mcp = f"연결 안 됨: {self.code.error}"
        web = "사용 가능 (답변 후 물어봄)" if self.web_available else "사용 불가 (TAVILY_API_KEY 없음)"
        return Status(
            pdf_files=stats.files if stats else 0,
            chunks=stats.chunks if stats else 0,
            last_updated=stats.last_updated if stats else None,
            code_root=code_root,
            mcp=mcp,
            web=web,
            langfuse=self.langfuse_status,
            thread_id=self.thread_id,
        )

    def check_langfuse(self) -> None:
        ok, message = self.tracer.check()
        self.langfuse_status = message

    async def run_index(self) -> None:
        if self.index is None:
            self.console.print("색인을 사용할 수 없습니다.")
            return

        with self.console.status("색인 중 (변경된 PDF만)", spinner="dots") as status:

            def progress(i: int, total: int, source: str) -> None:
                status.update(f"색인 중 [{i}/{total}] {source}")

            report = await asyncio.to_thread(self.index.sync, False, progress)
        skipped = sum(len(v) for v in report.skipped_pages.values())
        self.console.print(
            f"색인 완료 · 추가 {len(report.added)} · 변경 {len(report.updated)} · 삭제 {len(report.removed)} · "
            f"그대로 {len(report.unchanged)} · 건너뛴 페이지 {skipped} · 실패 {len(report.failed)} "
            f"({report.seconds:.1f}s)"
        )
        for source, error in report.failed.items():
            self.console.print(Text(f"  실패: {source} - {error}", style="red"))

    async def handle_command(self, cmd: str) -> bool:
        """명령을 처리한다. 종료면 False."""
        if cmd == "/quit":
            return False
        if cmd == "/help":
            render_help(self.console)
        elif cmd == "/status":
            self.check_langfuse()
            render_status(self.console, self.status())
        elif cmd == "/reset":
            self.thread_id = str(uuid.uuid4())
            self.console.print(f"대화 맥락을 초기화했습니다 (thread {self.thread_id[:8]}).")
        elif cmd == "/index":
            await self.run_index()
        else:
            self.console.print("모르는 명령입니다. /help 로 목록을 보세요.")
        return True

    async def handle_line(self, line: str) -> bool:
        """입력 한 줄을 처리한다. 종료면 False."""
        while line is not None:
            text = line.strip()
            if not text:
                return True
            cmd = parse_command(text)
            if cmd:
                return await self.handle_command(cmd)
            line = await self.ask(text)
        return True

    async def loop(self) -> None:
        while True:
            try:
                line = await self.input_fn("질문> ")
            except (EOFError, KeyboardInterrupt):
                break
            try:
                if not await self.handle_line(line):
                    break
            except (EOFError, KeyboardInterrupt):
                break
            except Exception as e:  # noqa: BLE001 - 한 질문 실패가 앱을 끝내지 않게
                from src.llm import explain_error

                self.console.print(Text(f"오류: {explain_error(e)}", style="red"))


# ---------------------------------------------------------------------------
# 시작
# ---------------------------------------------------------------------------


async def console_input(console: Console) -> InputFn:
    async def read(prompt: str) -> str:
        return await asyncio.to_thread(console.input, Text(prompt, style="bold"))

    return read


async def main() -> int:
    from src.agent import build_agents
    from src.config import ConfigError, load_settings
    from src.graph import build_graph
    from src.guards import make_classifier
    from src.mcp_client import CodeTools
    from src.observability import Tracer
    from src.rag import LectureIndex, make_search_tool
    from src.tools import make_web_search_tool

    console = Console()
    settings = load_settings()
    try:
        settings.require_bedrock()
    except ConfigError as e:
        console.print(Text(str(e), style="red"))
        return 1

    with console.status("시작 중: 임베딩 모델·MCP 서버·Langfuse 연결", spinner="dots"):
        index = LectureIndex(settings)
        await asyncio.to_thread(lambda: index.vectorstore)  # 임베딩 모델을 미리 불러 둔다
        code = await CodeTools(settings.code_root).connect()
        web_tool = make_web_search_tool(settings)
        agents = build_agents(settings, local_tools=[make_search_tool(index), *code.tools], web_tool=web_tool)
        graph = build_graph(agents, make_classifier(), settings)
        tracer = Tracer(settings)

    app = App(
        console, settings, graph=graph, tracer=tracer, input_fn=await console_input(console), index=index, code=code,
        web_enabled=web_tool is not None,
    )
    app.check_langfuse()
    render_status(console, app.status())
    try:
        await app.loop()
    finally:
        await code.__aexit__(None, None, None)
        tracer.shutdown()
        console.print("종료합니다.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(0)
