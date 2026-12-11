"""RAGAS 평가 테스트 (실제 모델 호출 없음).

상태 → 샘플 변환, 채점 대상 선별, jsonl 저장·읽기, 보고서·진단, 가짜 모델로 어댑터 동작을 확인한다.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from src.evaluate import load_cases
from src.ragas_eval import (
    METRICS,
    LangChainRagasEmbeddings,
    LangChainRagasLLM,
    SampleScore,
    averages,
    build_metrics,
    diagnose,
    latest_samples_file,
    load_samples,
    previous_summary,
    render_report,
    save_samples,
    score_sample,
    skip_reason,
    to_sample,
)

PDF = {"kind": "pdf", "file": "a.pdf", "page": 2, "excerpt": "RAG는 환각을 줄인다."}
CODE = {"kind": "code", "path": "x.py", "start": 1, "end": 5, "cell": None, "excerpt": "1: print('hi')"}
WEB = {"kind": "web", "url": "https://docs.example.com", "title": "t", "excerpt": "웹 본문"}


def state(**kw) -> dict:
    base = {"answer": "RAG는 환각을 줄입니다 [1].", "final_sources": [PDF], "phase": "local"}
    return {**base, **kw}


def sample(**kw) -> dict:
    s = to_sample("q01", "RAG가 왜 필요해?", {}, "환각을 줄이려고", state(), eval_pass=True, trace_id="t1", search_mode="hybrid_rerank")
    return {**s, **kw}


# ---------------------------------------------------------------------------
# 상태 → 샘플
# ---------------------------------------------------------------------------


def test_to_sample_uses_excerpts_in_citation_order():
    st = state(final_sources=[PDF, CODE, {**WEB, "excerpt": ""}, WEB], phase="web")
    s = to_sample("q05", "질문", {}, "기준", st, eval_pass=False, trace_id="abc", search_mode="vector")
    assert s["retrieved_contexts"] == [PDF["excerpt"], CODE["excerpt"], WEB["excerpt"]]  # 빈 본문 제외, 순서 유지
    assert s["user_input"] == "질문" and s["response"] == st["answer"] and s["reference"] == "기준"
    assert s["ragas"] is True and s["skip_reason"] is None
    assert (s["phase"], s["trace_id"], s["search_mode"], s["eval_pass"]) == ("web", "abc", "vector", False)


@pytest.mark.parametrize(
    "expect,st,reference,reason",
    [
        ({"refused": True}, {"refused": True, "answer": "거절"}, "", "차단 질문"),
        ({}, {"refused": True, "answer": "거절", "final_sources": [PDF]}, "기준", "차단 질문"),
        ({"not_found": True}, state(), "기준", "'찾지 못했다' 질문"),
        ({}, state(), "", "기준 답변 없음"),
        ({}, state(answer=""), "기준", "답변 없음"),
        ({}, state(final_sources=[]), "기준", "검색된 문맥 없음"),
        ({}, state(final_sources=[{**PDF, "excerpt": ""}]), "기준", "검색된 문맥 없음"),
        ({}, state(), "기준", None),
    ],
)
def test_skip_reason(expect, st, reference, reason):
    assert skip_reason(expect, st, reference) == reason


def test_eval_questions_reference_targets():
    """기준 답변은 근거가 있는 질문(q01~q08)에만 있고, 차단·'찾지 못했다' 질문에는 없다."""
    cases = {c.id: c for c in load_cases()}
    with_ref = sorted(cid for cid, c in cases.items() if c.reference)
    assert with_ref == [f"q0{i}" for i in range(1, 9)]
    for c in cases.values():
        if c.expect.get("refused") or c.expect.get("not_found"):
            assert not c.reference


def test_samples_jsonl_roundtrip(tmp_path):
    rows = [sample(), sample(id="q10", ragas=False, skip_reason="차단 질문", user_input="키 알려줘")]
    path = save_samples(rows, tmp_path / "samples-20261211-100000.jsonl")
    assert load_samples(path) == rows
    assert "키 알려줘" in path.read_text(encoding="utf-8")  # 한국어가 이스케이프되지 않음
    save_samples(rows[:1], tmp_path / "samples-20261211-120000.jsonl")
    assert latest_samples_file(tmp_path).name == "samples-20261211-120000.jsonl"
    assert latest_samples_file(tmp_path / "none") is None


# ---------------------------------------------------------------------------
# 어댑터 (가짜 모델)
# ---------------------------------------------------------------------------


class FakeStructuredModel:
    """`with_structured_output(schema)`로 schema별 미리 정한 답을 돌려주는 가짜 LangChain 모델."""

    def __init__(self, answers: dict[str, object]):
        self.answers = answers
        self.schemas: list[str] = []

    def with_structured_output(self, schema):
        model = self

        class Bound:
            def invoke(self, prompt):
                model.schemas.append(schema.__name__)
                return model.answers[schema.__name__](schema)

            async def ainvoke(self, prompt):
                return self.invoke(prompt)

        return Bound()


def test_llm_adapter_runs_real_faithfulness_metric():
    """어댑터가 RAGAS 검증을 통과하고, 실제 Faithfulness 지표 계산 흐름이 돌아간다 (2문장 중 1개 근거 → 0.5)."""
    from ragas.metrics.collections import Faithfulness

    fake = FakeStructuredModel(
        {
            "StatementGeneratorOutput": lambda s: s(statements=["RAG는 환각을 줄인다.", "RAG는 GPU를 줄인다."]),
            "NLIStatementOutput": lambda s: s.model_validate(
                {
                    "statements": [
                        {"statement": "RAG는 환각을 줄인다.", "reason": "본문에 있음", "verdict": 1},
                        {"statement": "RAG는 GPU를 줄인다.", "reason": "본문에 없음", "verdict": 0},
                    ]
                }
            ),
        }
    )
    llm = LangChainRagasLLM(fake)
    result = asyncio.run(
        Faithfulness(llm=llm).ascore(user_input="q", response="a", retrieved_contexts=["RAG는 환각을 줄인다."])
    )
    assert result.value == pytest.approx(0.5)
    assert llm.calls == 2
    assert fake.schemas == ["StatementGeneratorOutput", "NLIStatementOutput"]


def test_embeddings_adapter_uses_query_embedding():
    class FakeEmb:
        def embed_query(self, text):
            return [1.0, float(len(text))]

        def embed_documents(self, texts):  # 쓰이면 안 됨
            raise AssertionError

    emb = LangChainRagasEmbeddings(FakeEmb())
    assert emb.embed_text("abc") == [1.0, 3.0]
    assert asyncio.run(emb.aembed_texts(["a", "bb"])) == [[1.0, 1.0], [1.0, 2.0]]


def test_build_metrics_accepts_adapters():
    metrics = build_metrics(LangChainRagasLLM(FakeStructuredModel({})), LangChainRagasEmbeddings(object()))
    assert tuple(metrics) == METRICS


def test_score_sample_keeps_other_metrics_when_one_fails():
    class Ok:
        def __init__(self, v):
            self.v = v

        async def ascore(self, **kw):
            class R:
                value = self.v

            return R()

    class Boom:
        async def ascore(self, **kw):
            raise RuntimeError("throttled")

    metrics = {
        "faithfulness": Ok(0.9),
        "answer_relevancy": Ok(float("nan")),  # NaN은 점수 없음으로
        "context_precision": Boom(),
        "context_recall": Ok(1.0),
    }
    r = asyncio.run(score_sample(sample(), metrics))
    assert r.scores == {"faithfulness": 0.9, "answer_relevancy": None, "context_precision": None, "context_recall": 1.0}
    assert "throttled" in r.errors["context_precision"]
    assert r.trace_id == "t1"


# ---------------------------------------------------------------------------
# 집계·진단·보고서
# ---------------------------------------------------------------------------


def results() -> list[SampleScore]:
    return [
        SampleScore("q01", {"faithfulness": 1.0, "answer_relevancy": 0.8, "context_precision": 0.5, "context_recall": None}),
        SampleScore("q02", {"faithfulness": 0.8, "answer_relevancy": 0.9, "context_precision": 0.7, "context_recall": 0.4}),
    ]


def test_averages_ignore_missing_scores():
    avg = averages(results())
    assert avg["faithfulness"] == pytest.approx(0.9)
    assert avg["context_precision"] == pytest.approx(0.6)
    assert avg["context_recall"] == pytest.approx(0.4)
    assert averages([])["faithfulness"] is None


def test_diagnose_points_to_retriever_or_generator():
    lines = diagnose({"faithfulness": 0.95, "answer_relevancy": 0.5, "context_precision": 0.9, "context_recall": 0.3})
    assert len(lines) == 2
    assert lines[0].startswith("answer_relevancy") and "생성기" in lines[0]
    assert lines[1].startswith("context_recall") and "검색기" in lines[1] and "chunk_size" in lines[1]
    assert diagnose({m: 0.9 for m in METRICS}) == []


def test_report_round1_and_round2_comparison(tmp_path):
    samples = [sample(id="q01"), sample(id="q02", eval_pass=False), sample(id="q10", ragas=False, skip_reason="차단 질문")]
    now = datetime(2026, 12, 11, 10, 0)
    r1 = render_report(1, samples, results(), label="하이브리드+재랭킹", samples_file=".eval/s.jsonl", llm_calls=40, now=now)
    assert "# RAGAS 평가 Round 1 — 하이브리드+재랭킹" in r1
    assert "| context_precision | 검색기 (노이즈) | 0.60 |" in r1
    assert "- 2 / 3 통과" in r1
    assert "| q10 | - | - | - | - | 통과 (차단 질문) |" in r1
    assert "| q02 | 0.80 | 0.90 | 0.70 | 0.40 | 실패 |" in r1
    assert "q01 context_precision 0.50" in r1  # 낮은 질문 목록
    assert samples[0]["response"] not in r1  # 답변 전문은 넣지 않음
    (tmp_path / "round1_report.md").write_text(r1, encoding="utf-8")

    prev = previous_summary(2, tmp_path)
    assert prev[0] == 1 and prev[1]["averages"]["faithfulness"] == pytest.approx(0.9)
    assert previous_summary(1, tmp_path) is None  # 자기보다 앞선 회차만

    better = [SampleScore("q01", {m: 1.0 for m in METRICS}), SampleScore("q02", {m: 1.0 for m in METRICS})]
    r2 = render_report(2, [{**s, "eval_pass": True} for s in samples], better, previous=prev, now=now)
    assert "| 지표 | 진단 대상 | Round 1 | Round 2 | 변화 |" in r2
    assert "| context_recall | 검색기 (누락) | 0.40 | 1.00 | +0.60 |" in r2
    assert "Round 1: 2 / 3 (변화 +1건)" in r2
    assert "모든 지표가 0.7 이상" in r2


def test_report_lists_scoring_errors():
    r = SampleScore("q01", {m: 0.9 for m in METRICS}, errors={"context_recall": "RuntimeError: x"})
    text = render_report(1, [sample()], [r])
    assert "채점 오류" in text and "q01 context_recall: RuntimeError: x" in text


# ---------------------------------------------------------------------------
# 실자료 평가 실행 → 샘플 (가짜 런타임)
# ---------------------------------------------------------------------------


def test_run_case_attaches_ragas_sample():
    from contextlib import contextmanager
    from types import SimpleNamespace

    from src.evaluate import Case, run_case
    from src.observability import TraceRun

    final = {
        "answer": "RAG는 환각을 줄입니다 [1].",
        "final_sources": [PDF],
        "phase": "local",
        "guard": {},
        "sources": [PDF],
    }

    class FakeGraph:
        async def ainvoke(self, inp, config):
            return final

    class FakeTracer:
        @contextmanager
        def trace(self, name, **kw):
            yield TraceRun(trace_id="trace-1")

    rt = SimpleNamespace(
        settings=SimpleNamespace(bedrock_model_id="m", search_mode="vector"),
        graph=FakeGraph(),
        tracer=FakeTracer(),
        web_enabled=False,
    )
    case = Case("q01", "RAG가 왜 필요해?", {"sources": ["a.pdf p.2"]}, reference="환각을 줄이려고")
    result = asyncio.run(run_case(rt, case, "s"))
    assert result.passed
    s = result.sample
    assert s["ragas"] and s["trace_id"] == "trace-1" and s["search_mode"] == "vector" and s["eval_pass"] is True
    assert s["retrieved_contexts"] == [PDF["excerpt"]] and s["reference"] == "환각을 줄이려고"


def test_tracer_score_trace_is_noop_without_keys():
    from types import SimpleNamespace

    from src.observability import Tracer

    tracer = Tracer(SimpleNamespace(langfuse_enabled=False))
    tracer.score_trace("t", "ragas_faithfulness", 0.9)  # 키가 없으면 아무것도 보내지 않음
