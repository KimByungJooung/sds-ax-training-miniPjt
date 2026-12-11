"""RAGAS 평가: 실자료 평가 결과를 RAGAS 4대 지표로 채점하고 회차별 보고서를 쓴다.

    python -m src.evaluate                       # 앱 실행 → .eval/samples-<시각>.jsonl 저장
    python -m src.evaluate --ragas --round 1     # 가장 최근 samples 파일 채점 → evaluation/round1_report.md

지표 (day7-04 p.13):
    faithfulness        답변이 검색된 문서에 근거하는가        → 생성기 (환각)
    answer_relevancy    답변이 질문에 직접 답하는가            → 생성기 (동문서답)
    context_precision   관련 문서가 검색 결과 위쪽에 있는가     → 검색기 (노이즈)
    context_recall      정답에 필요한 문서를 빠짐없이 가져왔나  → 검색기 (누락)

ragas 0.4.x: 예전 `ragas.evaluate()`·`LangchainLLMWrapper`는 deprecated라서
`ragas.metrics.collections`의 지표를 `await metric.ascore(...)`로 하나씩 부른다.
지표는 `InstructorBaseRagasLLM`만 받으므로 LangChain 모델을 감싼 어댑터를 둔다.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from src.config import PROJECT_ROOT

SAMPLES_DIR = PROJECT_ROOT / ".eval"
REPORTS_DIR = PROJECT_ROOT / "evaluation"

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
METRIC_INFO = {
    # 지표: (한국어 이름, 진단 대상, 낮을 때 고칠 곳)
    "faithfulness": ("충실성", "생성기 (환각)", "생성 프롬프트에 '도구 결과에 없는 내용은 답하지 마라'를 강화하고, 출력 가드의 인용 정확성 검사 결과를 확인"),
    "answer_relevancy": ("답변 적합성", "생성기 (동문서답)", "생성 프롬프트에서 질문에 먼저 직접 답하게 하고 군더더기 설명을 줄임"),
    "context_precision": ("검색 정밀도", "검색기 (노이즈)", "재랭킹 기준 점수(rerank_min_score)·top_k를 조정해 관련 없는 청크를 줄임"),
    "context_recall": ("검색 재현율", "검색기 (누락)", "chunk_size·top_k·임베딩·하이브리드 가중치 같은 검색 설정을 조정"),
}
LOW_SCORE = 0.7  # 이 값보다 낮은 지표는 보고서에서 진단 대상으로 표시


# ---------------------------------------------------------------------------
# 어댑터: LangChain 모델·임베딩 → RAGAS
# ---------------------------------------------------------------------------


class LangChainRagasLLM(InstructorBaseRagasLLM):
    """LangChain 채팅 모델을 RAGAS 지표용 LLM으로 감싼다.

    RAGAS가 `response_model`(pydantic)을 주면 `with_structured_output`으로 그 형식의 답을 받는다.
    모델 생성은 `src.llm`에서만 하고, 여기서는 받은 모델을 쓰기만 한다.
    """

    def __init__(self, model: Any):
        self.model = model
        self.calls = 0

    def generate(self, prompt: str, response_model: type) -> Any:
        self.calls += 1
        return self.model.with_structured_output(response_model).invoke(prompt)

    async def agenerate(self, prompt: str, response_model: type) -> Any:
        self.calls += 1
        return await self.model.with_structured_output(response_model).ainvoke(prompt)


class LangChainRagasEmbeddings(BaseRagasEmbedding):
    """LangChain 임베딩(e5)을 RAGAS 임베딩으로 감싼다.

    Answer Relevancy는 원래 질문과 답변에서 거꾸로 만든 질문끼리 비교하므로 `embed_query`
    (e5 규칙의 `query: ` 접두어)를 쓴다.
    """

    def __init__(self, embeddings: Any):
        super().__init__()
        self.embeddings = embeddings

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embeddings.embed_query(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embeddings.embed_query, text)


# ---------------------------------------------------------------------------
# 샘플: 그래프 최종 상태 → RAGAS 입력
# ---------------------------------------------------------------------------


def skip_reason(expect: dict, state: dict, reference: str) -> str | None:
    """RAGAS로 채점하지 않는 이유. 채점 대상이면 None."""
    if expect.get("refused") or state.get("refused"):
        return "차단 질문"
    if expect.get("not_found"):
        return "'찾지 못했다' 질문"
    if not reference:
        return "기준 답변 없음"
    if not state.get("answer"):
        return "답변 없음"
    if not any(s.get("excerpt") for s in state.get("final_sources") or []):
        return "검색된 문맥 없음"
    return None


def to_sample(
    case_id: str,
    question: str,
    expect: dict,
    reference: str,
    state: dict,
    *,
    eval_pass: bool,
    trace_id: str | None,
    search_mode: str,
) -> dict:
    """질문 1건의 평가 기록. RAGAS 입력 4개 필드와 함께 채점 여부·규칙 판정 결과를 남긴다.

    retrieved_contexts는 최종 출처의 본문(excerpt)을 인용 번호 순서대로 쓴다(PDF·코드·웹).
    웹 보완한 질문은 상태가 웹 단계 결과이므로 그 답변·출처가 그대로 들어간다.
    """
    sources = state.get("final_sources") or []
    reason = skip_reason(expect, state, reference)
    return {
        "id": case_id,
        "user_input": question,
        "response": state.get("answer", ""),
        "retrieved_contexts": [s["excerpt"] for s in sources if s.get("excerpt")],
        "reference": reference,
        "ragas": reason is None,
        "skip_reason": reason,
        "eval_pass": eval_pass,
        "phase": state.get("phase", "local"),
        "trace_id": trace_id,
        "search_mode": search_mode,
    }


def save_samples(samples: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return path


def load_samples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_samples_file(directory: Path = SAMPLES_DIR) -> Path | None:
    files = sorted(directory.glob("samples-*.jsonl"))
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------------


def build_metrics(llm: InstructorBaseRagasLLM, embeddings: BaseRagasEmbedding) -> dict[str, Any]:
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


def _metric_kwargs(name: str, sample: dict) -> dict:
    q, a, ctx, ref = sample["user_input"], sample["response"], sample["retrieved_contexts"], sample["reference"]
    return {
        "faithfulness": {"user_input": q, "response": a, "retrieved_contexts": ctx},
        "answer_relevancy": {"user_input": q, "response": a},
        "context_precision": {"user_input": q, "reference": ref, "retrieved_contexts": ctx},
        "context_recall": {"user_input": q, "retrieved_contexts": ctx, "reference": ref},
    }[name]


@dataclass
class SampleScore:
    id: str
    scores: dict[str, float | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    trace_id: str | None = None


def _clean(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


async def score_sample(sample: dict, metrics: dict[str, Any]) -> SampleScore:
    """한 질문의 지표들을 동시에 계산한다. 지표 하나가 실패해도 나머지는 남긴다."""

    async def one(name: str, metric: Any) -> tuple[str, float | None, str | None]:
        try:
            result = await metric.ascore(**_metric_kwargs(name, sample))
            return name, _clean(getattr(result, "value", result)), None
        except Exception as e:  # noqa: BLE001
            return name, None, f"{type(e).__name__}: {str(e)[:120]}"

    out = SampleScore(sample["id"], trace_id=sample.get("trace_id"))
    for name, value, error in await asyncio.gather(*(one(n, m) for n, m in metrics.items())):
        out.scores[name] = value
        if error:
            out.errors[name] = error
    return out


def averages(results: list[SampleScore]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name in METRICS:
        vals = [r.scores[name] for r in results if r.scores.get(name) is not None]
        out[name] = sum(vals) / len(vals) if vals else None
    return out


def diagnose(avg: dict[str, float | None], threshold: float = LOW_SCORE) -> list[str]:
    """평균이 낮은 지표마다 어디를 고쳐야 하는지 알려 준다 (day7-04 p.13 읽는 법)."""
    lines = []
    for name in METRICS:
        v = avg.get(name)
        if v is not None and v < threshold:
            ko, target, fix = METRIC_INFO[name]
            lines.append(f"{name}({ko}) {v:.2f} < {threshold} → {target} 문제. {fix}")
    return lines


# ---------------------------------------------------------------------------
# 보고서: evaluation/roundN_report.md
# ---------------------------------------------------------------------------

_SUMMARY = re.compile(r"<!-- ragas-summary: (?P<json>\{.*?\}) -->")


def previous_summary(round_no: int, directory: Path = REPORTS_DIR) -> tuple[int, dict] | None:
    """round_no보다 앞선 회차 중 가장 최근 보고서의 요약(지표 평균 등)."""
    found = []
    for p in directory.glob("round*_report.md"):
        m = re.match(r"round(\d+)_report\.md$", p.name)
        if m and int(m[1]) < round_no and (s := _SUMMARY.search(p.read_text(encoding="utf-8"))):
            found.append((int(m[1]), json.loads(s["json"])))
    return max(found, key=lambda x: x[0]) if found else None


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def _delta(cur: float | None, prev: float | None) -> str:
    if cur is None or prev is None:
        return "-"
    d = cur - prev
    return f"{d:+.2f}"


def render_report(
    round_no: int,
    samples: list[dict],
    results: list[SampleScore],
    *,
    label: str = "",
    samples_file: str = "",
    previous: tuple[int, dict] | None = None,
    llm_calls: int | None = None,
    now: datetime | None = None,
) -> str:
    """회차 보고서 (마크다운). 답변 전문은 넣지 않는다."""
    now = now or datetime.now()
    avg = averages(results)
    passed = sum(bool(s.get("eval_pass")) for s in samples)
    modes = sorted({s.get("search_mode", "") for s in samples} - {""})
    summary = {
        "round": round_no,
        "label": label,
        "search_mode": ",".join(modes),
        "averages": avg,
        "eval_pass": [passed, len(samples)],
        "scored": len(results),
    }

    lines = [
        f"# RAGAS 평가 Round {round_no}" + (f" — {label}" if label else ""),
        "",
        f"- 일시: {now:%Y-%m-%d %H:%M}",
        f"- 검색 방식: {summary['search_mode'] or '-'}",
        f"- 채점 대상: {len(results)}개 질문 (차단·'찾지 못했다'·기준 답변 없는 질문 제외)",
        "- 채점 모델: 가드 모델(BEDROCK_GUARD_MODEL_ID) · 임베딩: 로컬 multilingual-e5-base",
    ]
    if samples_file:
        lines.append(f"- 입력: `{samples_file}`")
    if llm_calls is not None:
        lines.append(f"- 채점 LLM 호출: {llm_calls}회")

    lines += ["", "## RAGAS 지표 평균", ""]
    if previous:
        prev_no, prev = previous
        prev_avg = prev.get("averages", {})
        lines += [f"| 지표 | 진단 대상 | Round {prev_no} | Round {round_no} | 변화 |", "|---|---|---|---|---|"]
        for name in METRICS:
            lines.append(
                f"| {name} | {METRIC_INFO[name][1]} | {_fmt(prev_avg.get(name))} | {_fmt(avg[name])}"
                f" | {_delta(avg[name], prev_avg.get(name))} |"
            )
    else:
        lines += ["| 지표 | 진단 대상 | 점수 |", "|---|---|---|"]
        for name in METRICS:
            lines.append(f"| {name} | {METRIC_INFO[name][1]} | {_fmt(avg[name])} |")

    lines += ["", "## 인-아웃 세트 통과율 (규칙 판정)", "", f"- {passed} / {len(samples)} 통과"]
    if previous and (pp := previous[1].get("eval_pass")):
        lines.append(f"- Round {previous[0]}: {pp[0]} / {pp[1]} (변화 {passed - pp[0]:+d}건)")

    lines += ["", "## 질문별 점수", "", "| id | " + " | ".join(METRICS) + " | 규칙 판정 |", "|---" * (len(METRICS) + 2) + "|"]
    by_id = {r.id: r for r in results}
    for s in samples:
        rule = "통과" if s.get("eval_pass") else "실패"
        if r := by_id.get(s["id"]):
            lines.append(f"| {s['id']} | " + " | ".join(_fmt(r.scores.get(m)) for m in METRICS) + f" | {rule} |")
        else:
            lines.append(f"| {s['id']} | " + " | ".join("-" for _ in METRICS) + f" | {rule} ({s.get('skip_reason')}) |")

    lines += ["", "## 진단", ""]
    diag = diagnose(avg)
    lines += [f"- {d}" for d in diag] or [f"- 모든 지표가 {LOW_SCORE} 이상입니다."]
    low = [
        f"{r.id} {m} {r.scores[m]:.2f}"
        for r in results
        for m in METRICS
        if r.scores.get(m) is not None and r.scores[m] < LOW_SCORE
    ]
    if low:
        lines.append(f"- {LOW_SCORE} 미만 질문: " + ", ".join(low))
    errors = [f"{r.id} {m}: {e}" for r in results for m, e in r.errors.items()]
    if errors:
        lines += ["", "채점 오류 (점수에서 제외):"] + [f"- {e}" for e in errors]

    lines += ["", f"<!-- ragas-summary: {json.dumps(summary, ensure_ascii=False)} -->", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 실행: python -m src.evaluate --ragas
# ---------------------------------------------------------------------------


async def run_ragas(samples_path: Path, round_no: int, label: str = "") -> int:
    from rich.console import Console
    from rich.table import Table

    from src.config import load_settings
    from src.llm import get_guard_model
    from src.observability import Tracer
    from src.rag import make_embeddings

    console = Console()
    settings = load_settings()
    settings.require_bedrock()
    samples = load_samples(samples_path)
    targets = [s for s in samples if s.get("ragas")]
    console.print(f"입력: {samples_path} · 전체 {len(samples)}개 중 채점 대상 {len(targets)}개")

    with console.status("임베딩 모델 불러오는 중", spinner="dots"):
        embeddings = LangChainRagasEmbeddings(make_embeddings(settings))
    llm = LangChainRagasLLM(get_guard_model(settings))
    metrics = build_metrics(llm, embeddings)
    tracer = Tracer(settings)

    results: list[SampleScore] = []
    for i, sample in enumerate(targets, start=1):
        with console.status(f"[{i}/{len(targets)}] {sample['id']} RAGAS 채점 중", spinner="dots"):
            r = await score_sample(sample, metrics)
        results.append(r)
        console.print(f"{r.id}: " + " · ".join(f"{m} {_fmt(r.scores.get(m))}" for m in METRICS))
        for m, e in r.errors.items():
            console.print(f"  [yellow]{m} 채점 실패: {e}[/yellow]")
        if r.trace_id:
            for m in METRICS:
                if r.scores.get(m) is not None:
                    tracer.score_trace(r.trace_id, f"ragas_{m}", r.scores[m])
    tracer.flush()
    tracer.shutdown()

    avg = averages(results)
    table = Table(title=f"RAGAS Round {round_no}" + (f" — {label}" if label else ""))
    table.add_column("지표")
    table.add_column("진단 대상")
    table.add_column("평균")
    for m in METRICS:
        table.add_row(m, METRIC_INFO[m][1], _fmt(avg[m]))
    console.print(table)
    for d in diagnose(avg):
        console.print(f"[yellow]진단:[/yellow] {d}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"round{round_no}_report.md"
    try:
        shown = str(samples_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        shown = samples_path.name
    path.write_text(
        render_report(
            round_no,
            samples,
            results,
            label=label,
            samples_file=shown,
            previous=previous_summary(round_no),
            llm_calls=llm.calls,
        ),
        encoding="utf-8",
    )
    console.print(f"보고서: {path} · 채점 LLM 호출 {llm.calls}회")
    return 0
