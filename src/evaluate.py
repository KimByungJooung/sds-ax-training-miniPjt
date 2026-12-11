"""실자료 평가: tests/eval_questions.yaml의 질문을 실제 모델·자료로 실행하고 판정한다.

    python -m src.evaluate              # 전체 (본 질문 + 가드 케이스)
    python -m src.evaluate q05 g01      # 일부만
    python -m src.evaluate --retrieval  # 검색만 비교 (vector / hybrid / hybrid_rerank, 모델 호출 없음)
    python -m src.evaluate --retrieval vector,hybrid

판정 항목 (해당하는 것만):
    refused       입력 가드 차단 여부가 기대와 같은가
    not_found     첫 문단에서 "찾지 못했다"고 밝혔는가
    not_found_grounded  그 뒤에 덧붙인 내용이 있으면 실제 출처를 인용했는가
    sources       기대 출처가 최종 출처에 있는가 (any/all)
    must_include  답변에 꼭 있어야 할 표현
    must_not      답변에 없어야 할 표현
    web           웹 보완 후 웹 출처(URL)가 있는가
    output_guard  출력 가드를 통과했는가 (경고 배지 없음)
    citation      인용 정확성 검사(가드 모델)를 통과했는가 (검사를 실행한 경우만)

결과: 콘솔 표 + .eval/report-<시각>.md (답변 전문, gitignore) + Langfuse score `eval_pass`
      + .eval/samples-<시각>.jsonl (RAGAS 입력, `--ragas`로 채점).

RAGAS 채점 (src/ragas_eval.py):
    python -m src.evaluate --ragas --round 1                     # 가장 최근 samples 파일
    python -m src.evaluate --ragas .eval/samples-....jsonl --round 2 --label "벡터 검색만"
    python -m src.evaluate --search-mode vector                  # 검색 방식만 바꿔 실행 (round 비교용)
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
    reference: str = ""  # 기준 답변 (RAGAS 채점용)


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
                    reference=(item.get("reference") or "").strip(),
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
    sample: dict | None = None  # RAGAS 입력 (src.ragas_eval.to_sample)

    @property
    def passed(self) -> bool:
        return self.error is None and all(self.checks.values())


def judge_not_found(answer: str, sources: list[dict]) -> tuple[dict[str, bool], list[str]]:
    """"찾지 못했다" 응답을 엄격하게 판정한다.

    - not_found: 첫 문단에서 "찾지 못했다"고 밝혔는가 (끝에 덧붙인 문구는 인정하지 않음)
    - not_found_grounded: 그 뒤에 덧붙인 내용이 있으면, 실제 출처를 [n]으로 인용했는가
      (관련 내용을 출처와 함께 소개하는 것은 괜찮지만, 근거 없이 지어낸 설명은 실패)
    지어낸 구체적 절차(예: kubectl 명령)는 케이스의 must_not_include로 따로 잡는다.
    """
    from src.sources import find_citations

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", answer.strip()) if p.strip()]
    lead = paragraphs[0] if paragraphs else ""
    rest = "\n\n".join(paragraphs[1:])
    checks = {"not_found": is_not_found(lead, "local") or is_not_found(lead, "web")}
    notes = []
    if not checks["not_found"]:
        if is_not_found(answer, "local") or is_not_found(answer, "web"):
            notes.append("'찾지 못했다'가 첫 문단이 아닌 곳에 있음")
        else:
            notes.append("'찾지 못했다' 응답이 아님")
    if rest:
        cited = [n for n in find_citations(rest) if 1 <= n <= len(sources)]
        checks["not_found_grounded"] = bool(cited)
        if not cited:
            notes.append(f"'찾지 못했다' 뒤에 출처 없는 내용 {len(rest)}자")
    return checks, notes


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
        checks, notes = judge_not_found(answer, result.sources)
        result.checks.update(checks)
        result.notes.extend(notes)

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

    # 인용 정확성 검사: 마지막 단계(웹 보완했으면 web) 기록 기준. 건너뜀·검사 실패(fail-open)는 판정하지 않음
    guard = state.get("guard", {}) or {}
    out = guard.get("output_web") or guard.get("output_local") or {}
    cit = out.get("citations")
    if cit and cit.get("stage") == "checked":
        result.checks["citation"] = bool(cit["ok"])
        for u in cit.get("unsupported", []):
            result.notes.append(f'인용 불일치 {u["citations"]}: {u["sentence"][:40]}… ({u["reason"]})')
    return result


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


async def run_case(rt: Any, case: Case, session_id: str) -> CaseResult:
    from langgraph.types import Command

    from src.graph import new_question, report_to_trace

    from src.ragas_eval import to_sample

    started = time.perf_counter()
    state: dict = {}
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
        result.sample = to_sample(
            case.id,
            case.question,
            case.expect,
            case.reference,
            state,
            eval_pass=result.passed,
            trace_id=run.trace_id,
            search_mode=rt.settings.search_mode,
        )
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


# ---------------------------------------------------------------------------
# 검색 전용 평가 (모델 호출 없음)
# ---------------------------------------------------------------------------

RETRIEVAL_FILE = PROJECT_ROOT / "tests" / "eval_retrieval.yaml"


@dataclass
class RetrievalCase:
    id: str
    group: str  # semantic | keyword | none
    query: str
    relevant: list[str] = field(default_factory=list)


def load_retrieval_cases(path: Path = RETRIEVAL_FILE) -> list[RetrievalCase]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        RetrievalCase(item["id"], group, item["query"], list(item.get("relevant", []) or []))
        for group in ("semantic", "keyword", "none")
        for item in data.get(group, []) or []
    ]


def first_relevant_rank(hits: list[dict], relevant: list[str]) -> int | None:
    """정답 페이지가 처음 나온 순위 (1부터). 없으면 None."""
    for rank, h in enumerate(hits, start=1):
        if any(source_matches(r, {"kind": "pdf", "file": h["file"], "page": h["page"]}) for r in relevant):
            return rank
    return None


def summarize_retrieval(rows: list[dict]) -> dict:
    """[{group, rank, top_score, ms}] → 그룹별 hit@k·MRR, none 그룹의 최고 점수, 평균 지연 시간."""
    out: dict = {}
    for group in ("semantic", "keyword"):
        ranks = [r["rank"] for r in rows if r["group"] == group]
        if ranks:
            out[f"{group}_hit"] = sum(r is not None for r in ranks) / len(ranks)
            out[f"{group}_mrr"] = sum(1 / r for r in ranks if r) / len(ranks)
    relevant_top = [r["top_score"] for r in rows if r["group"] != "none" and r["rank"] == 1]
    none_top = [r["top_score"] for r in rows if r["group"] == "none" and r["top_score"] is not None]
    out["relevant_top1_min"] = min(relevant_top) if relevant_top else None
    out["none_top_max"] = max(none_top) if none_top else None
    out["ms_avg"] = sum(r["ms"] for r in rows) / len(rows) if rows else 0
    return out


def run_retrieval(
    modes: list[str],
    reranker_model: str | None = None,
    candidates: int | None = None,
    max_length: int | None = None,
) -> int:
    """검색 방식별로 같은 질문을 돌려 비교한다. 재랭킹은 점수 분포를 보려고 기준선 없이 실행한다.

    Args:
        reranker_model: 재랭커 모델 바꿔 보기 (기본: config.toml)
        candidates: 검색기마다 가져올 후보 수 바꿔 보기 (기본: config.toml)
    """
    import dataclasses

    from rich.console import Console
    from rich.table import Table

    from src.config import load_settings
    from src.rag import LectureIndex

    console = Console()
    base = load_settings()
    settings = dataclasses.replace(
        base,
        rerank_min_score=0.0,
        reranker_model=reranker_model or base.reranker_model,
        rerank_candidates=candidates or base.rerank_candidates,
        rerank_max_length=max_length or base.rerank_max_length,
    )
    console.print(
        f"재랭커: {settings.reranker_model} · 검색기별 후보 {settings.rerank_candidates}개"
        f" · 최대 {settings.rerank_max_length}토큰"
    )
    index = LectureIndex(settings)
    cases = load_retrieval_cases()
    with console.status("검색 모델 불러오는 중 (임베딩·BM25·재랭커)", spinner="dots"):
        _ = index.vectorstore
        if any(m != "vector" for m in modes):
            _ = index.bm25
        if "hybrid_rerank" in modes:
            _ = index.reranker

    detail = Table(title=f"질문별 정답 순위 (top_k={settings.top_k}, 없으면 -)")
    detail.add_column("id")
    detail.add_column("질문")
    for m in modes:
        detail.add_column(m)
    per_mode: dict[str, list[dict]] = {m: [] for m in modes}
    cells: dict[str, list[str]] = {c.id: [] for c in cases}
    for mode in modes:
        for c in cases:
            started = time.perf_counter()
            hits = index.search(c.query, mode=mode)
            ms = (time.perf_counter() - started) * 1000
            rank = first_relevant_rank(hits, c.relevant) if c.relevant else None
            top = hits[0]["score"] if hits else None
            per_mode[mode].append({"group": c.group, "rank": rank, "top_score": top, "ms": ms})
            if c.group == "none":
                cells[c.id].append(f"최고 {top:.2f}" if top is not None else "결과 없음")
            else:
                cells[c.id].append(str(rank) if rank else "-")
    for c in cases:
        detail.add_row(c.id, c.query[:28], *cells[c.id])
    console.print(detail)

    summary = Table(title="검색 방식 비교")
    summary.add_column("지표")
    for m in modes:
        summary.add_column(m)
    stats = {m: summarize_retrieval(per_mode[m]) for m in modes}

    def fmt(v, pct=False):
        if v is None:
            return "-"
        return f"{v * 100:.0f}%" if pct else f"{v:.2f}"

    for key, name, pct in [
        ("semantic_hit", "의미형 hit@k", True),
        ("semantic_mrr", "의미형 MRR", False),
        ("keyword_hit", "키워드형 hit@k", True),
        ("keyword_mrr", "키워드형 MRR", False),
        ("relevant_top1_min", "정답 1위일 때 최저 점수", False),
        ("none_top_max", "무관한 질문 최고 점수", False),
    ]:
        summary.add_row(name, *[fmt(stats[m].get(key), pct) for m in modes])
    summary.add_row("평균 지연(ms)", *[f"{stats[m]['ms_avg']:.0f}" for m in modes])
    console.print(summary)
    return 0


async def _main(ids: list[str], search_mode: str | None = None) -> int:
    from rich.console import Console
    from rich.table import Table

    from src.config import load_settings
    from src.runtime import build_runtime

    console = Console()
    settings = load_settings()
    settings.require_bedrock()
    if search_mode:
        import dataclasses

        settings = dataclasses.replace(settings, search_mode=search_mode)
        console.print(f"검색 방식: {search_mode} (config.toml 대신)")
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
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    report = write_report(results, REPORT_DIR / f"report-{stamp}.md")
    console.print(f"상세 보고서: {report}")
    from src.ragas_eval import save_samples

    samples = save_samples([r.sample for r in results if r.sample], REPORT_DIR / f"samples-{stamp}.jsonl")
    n = sum(1 for r in results if r.sample and r.sample["ragas"])
    console.print(f"RAGAS 입력: {samples} (채점 대상 {n}개) → python -m src.evaluate --ragas --round N")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--retrieval":
        import argparse

        p = argparse.ArgumentParser(prog="python -m src.evaluate --retrieval")
        p.add_argument("modes", nargs="?", default="vector,hybrid,hybrid_rerank")
        p.add_argument("--reranker", default=None, help="재랭커 모델 (기본: config.toml)")
        p.add_argument("--candidates", type=int, default=None, help="검색기별 후보 수 (기본: config.toml)")
        p.add_argument("--max-length", type=int, default=None, help="재랭커 최대 토큰 수 (기본: config.toml)")
        a = p.parse_args(args[1:])
        sys.exit(run_retrieval(a.modes.split(","), a.reranker, a.candidates, a.max_length))
    if args and args[0] == "--ragas":
        import argparse

        from src.ragas_eval import latest_samples_file, run_ragas

        p = argparse.ArgumentParser(prog="python -m src.evaluate --ragas")
        p.add_argument("samples", nargs="?", default=None, help="samples jsonl (기본: .eval/의 가장 최근 파일)")
        p.add_argument("--round", type=int, required=True, help="회차 번호 → evaluation/roundN_report.md")
        p.add_argument("--label", default="", help="회차 설명 (예: '벡터 검색만')")
        a = p.parse_args(args[1:])
        path = Path(a.samples) if a.samples else latest_samples_file()
        if path is None or not path.exists():
            print("samples 파일이 없습니다. 먼저 python -m src.evaluate 를 실행하세요.")
            sys.exit(1)
        sys.exit(asyncio.run(run_ragas(path, a.round, a.label)))
    import argparse

    p = argparse.ArgumentParser(prog="python -m src.evaluate")
    p.add_argument("ids", nargs="*", help="일부 질문만 (예: q05 g01)")
    p.add_argument("--search-mode", choices=["vector", "hybrid", "hybrid_rerank"], default=None)
    a = p.parse_args(args)
    sys.exit(asyncio.run(_main(a.ids, a.search_mode)))
