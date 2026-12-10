"""커스텀 미들웨어: 출처 수집(SourceCollectorMiddleware), 지연 시간 기록(TimingMiddleware).

두 미들웨어 모두 에이전트 상태에 값을 누적한다 (`operator.add` 리듀서).
    sources: [{"kind": "pdf"|"code"|"web", ...}]  — 인덱스 0이 인용 번호 [1]
    timings: [{"type": "model"|"tool", "name", "ms"}]
"""

from __future__ import annotations

import logging
import operator
import re
import time
from collections import OrderedDict
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, ExtendedModelResponse
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from src.sources import CodeSource, PdfSource, WebSource, label, to_dict

logger = logging.getLogger(__name__)


class SourceState(AgentState):
    sources: NotRequired[Annotated[list[dict], operator.add]]


class TimingState(AgentState):
    timings: NotRequired[Annotated[list[dict], operator.add]]


# ---------------------------------------------------------------------------
# 도구 결과 → 출처
# ---------------------------------------------------------------------------

_READ_HEADER = re.compile(r"^(?P<path>.+?) \(L(?P<start>\d+)-(?P<end>\d+) / 전체 \d+줄\)")
_CELL_HEADER = re.compile(r"^\s*(?P<line>\d+)\| \[cell (?P<cell>\d+)\] \((?:code|markdown|raw)\)")
_GREP_LINE = re.compile(r"^(?P<path>[^\n:]+?):(?P<line>\d+): ")


def message_text(content: Any) -> str:
    """ToolMessage content(문자열 또는 content 블록 목록)를 텍스트로."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


DEFAULT_EXCERPT_CHARS = 1500


def parse_code_read(text: str, excerpt_chars: int = DEFAULT_EXCERPT_CHARS) -> list[CodeSource]:
    """read_code_file 결과 → 출처. excerpt는 읽은 줄 그대로(노트북은 셀별 블록)."""
    m = _READ_HEADER.match(text)
    if not m:
        return []
    path, start, end = m["path"], int(m["start"]), int(m["end"])
    lines = text.splitlines()[1:]
    if path.lower().endswith(".ipynb"):
        cells: list[tuple[int, list[str]]] = []
        for line in lines:
            c = _CELL_HEADER.match(line)
            if c:
                cells.append((int(c["cell"]), [line]))
            elif cells:
                cells[-1][1].append(line)
        if cells:
            return [CodeSource(path, cell=n, excerpt="\n".join(body)[:excerpt_chars]) for n, body in cells]
    return [CodeSource(path, start, end, excerpt="\n".join(lines)[:excerpt_chars])]


def parse_grep(text: str, excerpt_chars: int = DEFAULT_EXCERPT_CHARS) -> list[CodeSource]:
    """grep_code 결과 → 줄마다 출처. excerpt는 일치한 그 줄."""
    out: list[CodeSource] = []
    for line in text.splitlines():
        m = _GREP_LINE.match(line)
        if m:
            n = int(m["line"])
            out.append(CodeSource(m["path"], n, n, excerpt=line[:excerpt_chars]))
    return out


def extract_sources(tool_name: str, message: ToolMessage, excerpt_chars: int = DEFAULT_EXCERPT_CHARS) -> list:
    """도구 결과에서 출처를 뽑는다. 출처가 없는 도구(list_code_tree)나 오류는 빈 목록.

    출처마다 본문 일부(excerpt, 최대 excerpt_chars자)를 함께 남겨 인용 정확성 검사에 쓴다.
    """
    if message.status == "error":
        return []
    artifact = getattr(message, "artifact", None)
    if tool_name == "search_lectures" and isinstance(artifact, list):
        return [
            PdfSource(a["file"], int(a["page"]), excerpt=str(a.get("excerpt", ""))[:excerpt_chars])
            for a in artifact
            if "file" in a
        ]
    if tool_name == "web_search" and isinstance(artifact, list):
        return [
            WebSource(a["url"], a.get("title", ""), excerpt=str(a.get("content", ""))[:excerpt_chars])
            for a in artifact
            if a.get("url")
        ]
    text = message_text(message.content)
    if tool_name == "read_code_file":
        return parse_code_read(text, excerpt_chars)
    if tool_name == "grep_code":
        return parse_grep(text, excerpt_chars)
    return []


def ordered_sources(sources: list[dict]) -> list[dict]:
    """상태의 출처 목록을 인용 번호(n) 순서로 정렬해 i번째 = [i+1]이 되게 한다.

    병렬 도구 호출에서는 번호표 번호(먼저 끝난 도구가 앞 번호)와 상태에 쌓이는 순서(호출 순서)가 다를 수 있다.
    n이 없는 출처(웹 단계에 넘겨받은 직전 출처)는 원래 위치를 번호로 본다.
    """
    keyed = [(s.get("n", i), i, s) for i, s in enumerate(sources, start=1)]
    return [s for _, _, s in sorted(keyed, key=lambda x: (x[0], x[1]))]


def citation_footer(sources: list, start: int) -> str:
    items = " · ".join(f"[{start + i}] {label(s)}" for i, s in enumerate(sources))
    return f"\n\n[인용 번호] 이 결과를 근거로 쓰면 다음 번호로 인용하세요 (위 결과 순서대로): {items}"


def with_footer(message: ToolMessage, footer: str) -> ToolMessage:
    content = message.content
    if isinstance(content, list):
        new_content: Any = [*content, {"type": "text", "text": footer}]
    else:
        new_content = f"{content}{footer}"
    return message.model_copy(update={"content": new_content})


def split_result(result: ToolMessage | Command) -> tuple[ToolMessage | None, dict]:
    """안쪽 미들웨어가 Command를 돌려줬을 수도 있으므로 ToolMessage와 나머지 업데이트로 나눈다."""
    if isinstance(result, ToolMessage):
        return result, {}
    update = dict(result.update or {}) if isinstance(result.update, dict) else {}
    messages = list(update.pop("messages", []))
    tool_msg = next((m for m in messages if isinstance(m, ToolMessage)), None)
    rest = [m for m in messages if m is not tool_msg]
    if rest:
        update["messages"] = rest
    return tool_msg, update


def merge_updates(*updates: dict) -> dict:
    merged: dict = {}
    for u in updates:
        for k, v in u.items():
            merged[k] = merged.get(k, []) + v if isinstance(v, list) and k in merged else v
    return merged


# ---------------------------------------------------------------------------
# 미들웨어
# ---------------------------------------------------------------------------


class SourceCollectorMiddleware(AgentMiddleware[SourceState]):
    """도구 결과를 출처(Source)로 상태에 쌓고, 모델이 쓸 인용 번호표를 결과 끝에 붙인다.

    한 번의 모델 응답에서 여러 도구가 동시에 실행되면 모두 같은 상태를 보므로,
    같은 AI 메시지에서 나온 호출끼리는 이미 배정한 번호를 기억해 겹치지 않게 한다.
    """

    state_schema = SourceState

    def __init__(self, max_tracked: int = 256, excerpt_chars: int = DEFAULT_EXCERPT_CHARS):
        super().__init__()
        self._allocated: OrderedDict[str, int] = OrderedDict()
        self._max_tracked = max_tracked
        self._excerpt_chars = excerpt_chars

    def _reserve(self, state: Any, tool_call_id: str, count: int) -> int:
        """이번 결과에 쓸 첫 번호(1부터)를 정하고 count개를 예약한다."""
        messages = state.get("messages", []) if isinstance(state, dict) else []
        ai_id = next(
            (
                m.id or tool_call_id
                for m in reversed(messages)
                if any(tc.get("id") == tool_call_id for tc in (getattr(m, "tool_calls", None) or []))
            ),
            tool_call_id,
        )
        base = len(state.get("sources", []) or []) if isinstance(state, dict) else 0
        used = self._allocated.get(ai_id, 0)
        self._allocated[ai_id] = used + count
        self._allocated.move_to_end(ai_id)
        while len(self._allocated) > self._max_tracked:
            self._allocated.popitem(last=False)
        return base + used + 1

    def _collect(self, request, result):
        tool_msg, extra = split_result(result)
        if tool_msg is None:
            return result
        sources = extract_sources(request.tool_call["name"], tool_msg, self._excerpt_chars)
        if not sources:
            if not extra:
                return tool_msg
            return Command(update=merge_updates({"messages": [tool_msg]}, extra))
        start = self._reserve(request.state, request.tool_call["id"], len(sources))
        tool_msg = with_footer(tool_msg, citation_footer(sources, start))
        # 번호표에 적은 번호(n)를 함께 저장한다. 병렬 도구 호출은 끝난 순서대로 번호를 받지만
        # 상태에는 호출 순서대로 쌓이므로, 쓰기 전에 ordered_sources()로 n 순서로 다시 맞춘다
        update = {
            "messages": [tool_msg],
            "sources": [{**to_dict(s), "n": start + i} for i, s in enumerate(sources)],
        }
        return Command(update=merge_updates(update, extra))

    def wrap_tool_call(self, request, handler):
        return self._collect(request, handler(request))

    async def awrap_tool_call(self, request, handler):
        return self._collect(request, await handler(request))


class TimingMiddleware(AgentMiddleware[TimingState]):
    """모델·도구 호출의 지연 시간(ms)을 상태의 timings에 남긴다.

    그래프가 실행을 마치면 이 값을 Langfuse 트레이스 메타데이터로 보낸다 (8단계).
    Langfuse는 observation마다 지연 시간을 따로도 기록하므로, 여기서는 요약용이다.
    """

    state_schema = TimingState

    @staticmethod
    def _model_name(request) -> str:
        model = getattr(request, "model", None)
        return getattr(model, "model_id", None) or getattr(model, "model", None) or type(model).__name__

    def _model_result(self, request, response, started: float):
        ms = round((time.perf_counter() - started) * 1000)
        timing = {"type": "model", "name": str(self._model_name(request)), "ms": ms}
        logger.debug("model call %sms", ms)
        if isinstance(response, ExtendedModelResponse):
            # 안쪽에서 이미 Command를 붙였으면 그대로 두고 timings만 더한다
            cmd = response.command
            update = dict(cmd.update or {}) if cmd and isinstance(cmd.update, dict) else {}
            update["timings"] = update.get("timings", []) + [timing]
            return ExtendedModelResponse(model_response=response.model_response, command=Command(update=update))
        return ExtendedModelResponse(model_response=response, command=Command(update={"timings": [timing]}))

    def wrap_model_call(self, request, handler):
        started = time.perf_counter()
        return self._model_result(request, handler(request), started)

    async def awrap_model_call(self, request, handler):
        started = time.perf_counter()
        return self._model_result(request, await handler(request), started)

    def _tool_result(self, request, result, started: float):
        ms = round((time.perf_counter() - started) * 1000)
        timing = {"type": "tool", "name": request.tool_call["name"], "ms": ms}
        tool_msg, extra = split_result(result)
        if tool_msg is None:
            return result
        return Command(update=merge_updates({"messages": [tool_msg]}, extra, {"timings": [timing]}))

    def wrap_tool_call(self, request, handler):
        started = time.perf_counter()
        return self._tool_result(request, handler(request), started)

    async def awrap_tool_call(self, request, handler):
        started = time.perf_counter()
        return self._tool_result(request, await handler(request), started)


def timing_summary(timings: list[dict]) -> dict:
    """Langfuse 메타데이터용 요약: 종류별 횟수·합계·최대 지연 시간."""
    summary: dict = {}
    for kind in ("model", "tool"):
        values = [t["ms"] for t in timings if t["type"] == kind]
        if values:
            summary[f"{kind}_calls"] = len(values)
            summary[f"{kind}_ms_total"] = sum(values)
            summary[f"{kind}_ms_max"] = max(values)
    return summary
