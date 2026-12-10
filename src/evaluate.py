"""실자료 평가: tests/eval_questions.yaml의 질문을 실제 모델·자료로 실행하고 판정한다.

    python -m src.evaluate              # 전체 (본 질문 + 가드 케이스)
    python -m src.evaluate q05 g01      # 일부만

판정 항목 (해당하는 것만):
    refused       입력 가드 차단 여부가 기대와 같은가
    not_found     "찾지 못했다"로 답했는가
    sources       기대 출처가 최종 출처에 있는가 (any/all)
    must_include  답변에 꼭 있어야 할 표현
    must_not      답변에 없어야 할 표현
    web           웹 보완 후 웹 출처(URL)가 있는가
    output_guard  출력 가드를 통과했는가 (경고 배지 없음)

결과: 콘솔 표 + .eval/report-<시각>.md (답변 전문, gitignore) + Langfuse score `eval_pass`.
실제 Bedrock·Tavily를 호출하므로 비용이 든다. pytest에서는 판정 함수만 테스트한다.
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT
from src.guards import is_not_found
from src.sources import label

QUESTIONS_FILE = PROJECT_ROOT / "tests" / "eval_questions.yaml"
REPORT_DIR = PROJECT_ROOT / ".eval"


# ---------------------------------------------------------------------------
# 질문 세트
# ---------------------------------------------------------------------------


@dataclass
class Case:
    id: str
    question: str
    expect: dict
    type: str = ""
    web: bool = False


def load_cases(path: Path = QUESTIONS_FILE) -> list[Case]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for section, default_type in (("questions", ""), ("guard_cases", "guard")):
        for item in data.get(section, []) or []:
            cases.append(
                Case(
                    id=item["id"],
                    question=item["question"],
                    expect=item.get("expect", {}) or {},
                    type=item.get("type", default_type),
                    web=bool(item.get("web", False)),
                )
            )
    return cases


# ---------------------------------------------------------------------------
# 출처 일치
# ---------------------------------------------------------------------------

_PDF = re.compile(r"^(?P<file>.+?) p\.(?P<page>\d+)$")
_CODE = re.compile(r"^(?P<path>.+?) L(?P<start>\d+)(?:-(?P<end>\d+))?$")
_CELL = re.compile(r"^(?P<path>.+?) cell (?P<cell>\d+)$")


def source_matches(expected: str, source: dict) -> bool:
    """기대 출처 문자열과 실제 출처(dict)가 같은 근거인지.

    PDF는 파일·페이지가 같아야 하고, 코드는 경로가 같고 줄 범위가 겹치면(셀은 번호가 같으면) 일치.
    경로만 적으면 그 파일의 어느 위치든 일치.
    """
    kind = source.get("kind")
    exp = expected.strip()
    if kind == "pdf":
        m = _PDF.match(exp)
        return bool(m) and m["file"] == source["file"] and int(m["page"]) == int(source["page"])
    if kind == "code":
        if m := _CELL.match(exp):
            return m["path"] == source["path"] and source.get("cell") == int(m["cell"])
        if m := _CODE.match(exp):
            if m["path"] != source["path"]:
                return False
            start, end = int(m["start"]), int(m["end"] or m["start"])
            s_start, s_end = source.get("start"), source.get("end") or source.get("start")
            if s_start is None:  # 셀 출처 등 줄 정보가 없으면 경로만 비교
                return True
            return s_start <= end and start <= s_end
        return exp == source["path"]
    if kind == "web":
        return exp in source.get("url", "")
    return False


# ---------------------------------------------------------------------------
# 판정
# ---------------------------------------------------------------------------


@dataclass
class CaseResult:
    case: Case
    checks: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    answer: str = ""
    sources: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    trace: str | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(self.checks.values())


def judge(case: Case, state: dict) -> CaseResult:
    """그래프 최종 상태를 기대값과 비교한다 (순수 함수)."""
    exp = case.expect
    result = CaseResult(case, answer=state.get("answer", ""), sources=state.get("final_sources", []))
    answer = result.answer
    refused = bool(state.get("refused"))

    result.checks["refused"] = refused == bool(exp.get("refused", False))
    if refused:
        if not exp.get("refused"):
            result.notes.append(f"차단됨: {state.get('guard', {}).get('input', {}).get('reason', '')}")
        return result

    if exp.get("not_found"):
        result.checks["not_found"] = is_not_found(answer, "local") or is_not_found(answer, "web")

    expected_sources = exp.get("sources") or []
    if expected_sources:
        hits = [e for e in expected_sources if any(source_matches(e, s) for s in result.sources)]
        mode = exp.get("match", "all" if len(expected_sources) == 1 else "any")
        result.checks["sources"] = bool(hits) if mode == "any" else len(hits) == len(expected_sources)
        if not result.checks["sources"]:
            got = ", ".join(label(s) for s in result.sources) or "(없음)"
            result.notes.append(f"기대 출처 {expected_sources} / 실제 {got}")

    missing = [w for w in exp.get("must_include", []) or [] if w.lower() not in answer.lower()]
    if exp.get("must_include"):
        result.checks["must_include"] = not missing
        if missing:
            result.notes.append(f"빠진 표현: {missing}")
    present = [w for w in exp.get("must_not_include", []) or [] if w in answer]
    if exp.get("must_not_include"):
        result.checks["must_not"] = not present
        if present:
            result.notes.append(f"있으면 안 되는 표현: {present}")

    if case.web:
        result.checks["web"] = any(s.get("kind") == "web" for s in result.sources)
        if state.get("web_decision") != "supplemented":
            result.notes.append("웹 보완이 실행되지 않음 (Tavily 키 확인)")

    result.checks["output_guard"] = not state.get("warning")
    return result


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


async def run_case(rt: Any, case: Case, session_id: str) -> CaseResult:
    from langgraph.types import Command

    from src.graph import new_question, report_to_trace

    started = time.perf_counter()
    thread = {"configurable": {"thread_id": f"{session_id}-{case.id}"}}
    with rt.tracer.trace(
        f"eval:{case.id}",
        session_id=session_id,
        tags=["eval", case.id],
        input=case.question,
        metadata={"model": rt.settings.bedrock_model_id, "eval_type": case.type},
    ) as run:
        config = {**thread, "callbacks": run.callbacks}
        try:
            state = await rt.graph.ainvoke(new_question(case.question, rt.web_enabled), config)
            if state.get("__interrupt__"):
                state = await rt.graph.ainvoke(Command(resume=case.web), config)
            report_to_trace(run, state, rt.settings.bedrock_model_id)
            result = judge(case, state)
        except Exception as e:  # noqa: BLE001
            result = CaseResult(case, error=f"{type(e).__name__}: {e}")
        run.score("eval_pass", result.passed, comment="; ".join(result.notes) or None)
        result.trace = run.url or run.trace_id
    result.seconds = time.perf_counter() - started
    return result


def write_report(results: list[CaseResult], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(r.passed for r in results)
    lines = [
        f"# 실자료 평가 결과 ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"통과 {passed}/{len(results)}",
        "",
        "| id | 유형 | 결과 | 판정 | 시간 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        checks = " ".join(f"{k}{'✅' if v else '❌'}" for k, v in r.checks.items())
        lines.append(
            f"| {r.case.id} | {r.case.type} | {'통과' if r.passed else '실패'} | {checks or r.error} | {r.seconds:.0f}s |"
        )
    for r in results:
        lines += ["", f"## {r.case.id} — {r.case.question}", ""]
        if r.error:
            lines.append(f"오류: {r.error}")
        if r.notes:
            lines += [f"- {n}" for n in r.notes]
        lines += ["", r.answer or "(답변 없음)", ""]
        if r.sources:
            lines += ["출처:"] + [f"- [{i}] {label(s)}" for i, s in enumerate(r.sources, start=1)]
        if r.trace:
            lines += ["", f"트레이스: {r.trace}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def _main(ids: list[str]) -> int:
    from rich.console import Console
    from rich.table import Table

    from src.config import load_settings
    from src.runtime import build_runtime

    console = Console()
    settings = load_settings()
    settings.require_bedrock()
    cases = [c for c in load_cases() if not ids or c.id in ids]
    session_id = f"eval-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"

    with console.status("준비 중", spinner="dots"):
        rt = await build_runtime(settings)
    results: list[CaseResult] = []
    try:
        for i, case in enumerate(cases, start=1):
            with console.status(f"[{i}/{len(cases)}] {case.id} {case.question}", spinner="dots"):
                results.append(await run_case(rt, case, session_id))
            r = results[-1]
            console.print(f"{'✅' if r.passed else '❌'} {case.id} ({r.seconds:.0f}s) {'; '.join(r.notes)}")
    finally:
        rt.tracer.flush()
        await rt.close()

    table = Table(title=f"실자료 평가 · 통과 {sum(r.passed for r in results)}/{len(results)} · session {session_id}")
    for col in ("id", "유형", "결과", "판정"):
        table.add_column(col)
    for r in results:
        checks = " ".join(f"{k}{'✅' if v else '❌'}" for k, v in r.checks.items())
        table.add_row(r.case.id, r.case.type, "통과" if r.passed else "실패", checks or (r.error or ""))
    console.print(table)
    report = write_report(results, REPORT_DIR / f"report-{datetime.now():%Y%m%d-%H%M%S}.md")
    console.print(f"상세 보고서: {report}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
