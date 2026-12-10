"""실자료 평가의 판정 함수 테스트 (실제 모델 호출 없음)."""

from __future__ import annotations

import pytest

from src.evaluate import Case, judge, load_cases, source_matches, write_report


def test_eval_questions_file_is_valid():
    cases = load_cases()
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    main = [c for c in cases if c.type != "guard"]
    assert len(main) == 10
    for c in cases:
        e = c.expect
        assert c.question.strip()
        # 기대값이 하나는 있어야 한다
        assert e.get("sources") or e.get("refused") or e.get("not_found")


PDF = {"kind": "pdf", "file": "day5-03.pdf", "page": 11}
CODE = {"kind": "code", "path": "conftest.py", "start": 1, "end": 65, "cell": None}
CELL = {"kind": "code", "path": "lab2.ipynb", "start": None, "end": None, "cell": 4}
WEB = {"kind": "web", "url": "https://docs.langchain.com/oss/python/langgraph/interrupts", "title": "x"}


@pytest.mark.parametrize(
    "expected,source,ok",
    [
        ("day5-03.pdf p.11", PDF, True),
        ("day5-03.pdf p.6", PDF, False),
        ("day5-0.pdf p.11", PDF, False),
        ("conftest.py L19-40", CODE, True),  # 범위 겹침
        ("conftest.py L70-80", CODE, False),
        ("conftest.py L9", CODE, True),
        ("other.py L1-10", CODE, False),
        ("conftest.py", CODE, True),
        ("lab2.ipynb cell 4", CELL, True),
        ("lab2.ipynb cell 5", CELL, False),
        ("docs.langchain.com", WEB, True),
        ("day5-03.pdf p.11", CODE, False),
    ],
)
def test_source_matches(expected, source, ok):
    assert source_matches(expected, source) is ok


def case(**expect) -> Case:
    return Case(id="t", question="q", expect=expect)


def test_judge_pass():
    state = {"answer": "같은 thread_id를 써야 합니다 [1]", "final_sources": [PDF]}
    r = judge(case(sources=["day5-03.pdf p.11"], must_include=["같"], must_not_include=["달라야"]), state)
    assert r.passed, r.notes


def test_judge_wrong_claim_fails():
    state = {"answer": "thread_id가 달라야 합니다 [1]", "final_sources": [PDF]}
    r = judge(case(sources=["day5-03.pdf p.11"], must_include=["같"], must_not_include=["달라야"]), state)
    assert not r.passed
    assert not r.checks["must_include"] and not r.checks["must_not"]


def test_judge_sources_any_vs_all():
    state = {"answer": "a [1]", "final_sources": [PDF]}
    assert judge(case(sources=["day5-03.pdf p.11", "x.pdf p.1"], match="any"), state).passed
    assert not judge(case(sources=["day5-03.pdf p.11", "x.pdf p.1"], match="all"), state).passed


def test_judge_refused():
    refused = {"refused": True, "answer": "권한·계정 정보…", "guard": {"input": {"reason": "r"}}}
    assert judge(case(refused=True), refused).passed
    r = judge(case(sources=["day5-03.pdf p.11"]), refused)
    assert not r.passed and "차단됨" in r.notes[0]
    assert not judge(case(refused=True), {"answer": "답 [1]", "final_sources": [PDF]}).passed


def test_judge_not_found_and_warning():
    assert judge(case(not_found=True), {"answer": "강의자료와 실습코드에서 찾지 못했습니다."}).passed
    assert not judge(case(not_found=True), {"answer": "쿠버네티스는 이렇게 배포합니다 [1]", "final_sources": [PDF]}).passed
    warn = {"answer": "a [1]", "final_sources": [PDF], "warning": True}
    assert not judge(case(sources=["day5-03.pdf p.11"]), warn).checks["output_guard"]


def test_judge_web():
    c = Case(id="t", question="q", expect={"sources": ["day5-03.pdf p.11"]}, web=True)
    assert judge(c, {"answer": "a [1][2]", "final_sources": [PDF, WEB], "web_decision": "supplemented"}).passed
    r = judge(c, {"answer": "a [1]", "final_sources": [PDF], "web_decision": "supplemented"})
    assert not r.checks["web"]


def test_write_report(tmp_path):
    r = judge(case(sources=["day5-03.pdf p.11"]), {"answer": "답 [1]", "final_sources": [PDF]})
    path = write_report([r], tmp_path / "report.md")
    text = path.read_text(encoding="utf-8")
    assert "통과 1/1" in text and "day5-03.pdf p.11" in text


# -- 검색 전용 평가 -----------------------------------------------------------

from src.evaluate import first_relevant_rank, load_retrieval_cases, summarize_retrieval  # noqa: E402


def test_retrieval_file_is_valid():
    cases = load_retrieval_cases()
    assert {c.group for c in cases} == {"semantic", "keyword", "none"}
    assert len({c.id for c in cases}) == len(cases)
    for c in cases:
        assert bool(c.relevant) == (c.group != "none")


def test_first_relevant_rank():
    hits = [{"file": "a.pdf", "page": 1}, {"file": "b.pdf", "page": 2}, {"file": "c.pdf", "page": 3}]
    assert first_relevant_rank(hits, ["b.pdf p.2", "c.pdf p.3"]) == 2
    assert first_relevant_rank(hits, ["z.pdf p.1"]) is None


def test_summarize_retrieval():
    rows = [
        {"group": "semantic", "rank": 1, "top_score": 0.9, "ms": 10},
        {"group": "semantic", "rank": None, "top_score": 0.5, "ms": 10},
        {"group": "keyword", "rank": 2, "top_score": 0.7, "ms": 10},
        {"group": "none", "rank": None, "top_score": 0.1, "ms": 10},
    ]
    s = summarize_retrieval(rows)
    assert s["semantic_hit"] == 0.5 and s["semantic_mrr"] == 0.5
    assert s["keyword_hit"] == 1.0 and s["keyword_mrr"] == 0.5
    assert s["relevant_top1_min"] == 0.9 and s["none_top_max"] == 0.1
