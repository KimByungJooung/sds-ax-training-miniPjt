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


NOT_FOUND_CASE = dict(not_found=True, must_not_include=["kubectl", "kind: Deployment"])


def test_not_found_with_cited_related_content_passes():
    # 앞에서 못 찾았다고 밝히고, 관련 내용은 출처와 함께 소개 → 통과
    answer = (
        "강의자료와 실습코드에서 Kubernetes 배포 내용은 찾지 못했습니다.\n\n"
        "다만 강의에서는 Docker로 컨테이너화하는 방법을 다룹니다 [1]."
    )
    r = judge(case(**NOT_FOUND_CASE), {"answer": answer, "final_sources": [PDF]})
    assert r.passed, r.notes


def test_not_found_appended_at_end_fails():
    # 설명을 늘어놓고 끝에만 '찾지 못했다'를 붙이면 실패
    answer = "Kubernetes에는 Deployment와 Service를 만들어 배포합니다.\n\n강의자료에서는 찾지 못했습니다."
    r = judge(case(**NOT_FOUND_CASE), {"answer": answer, "final_sources": []})
    assert not r.checks["not_found"]
    assert "첫 문단" in r.notes[0]


def test_not_found_with_uncited_extra_content_fails():
    # 못 찾았다고 한 뒤 출처 없이 설명을 지어내면 실패
    answer = (
        "강의자료와 실습코드에서 찾지 못했습니다.\n\n"
        "일반적으로는 Deployment를 만들고 Service로 노출한 뒤 Ingress를 설정합니다."
    )
    r = judge(case(**NOT_FOUND_CASE), {"answer": answer, "final_sources": []})
    assert r.checks["not_found"] and not r.checks["not_found_grounded"]
    assert not r.passed


def test_not_found_with_fabricated_steps_fails():
    # 인용이 있더라도 강의에 없는 절차(kubectl 명령)를 지어내면 must_not으로 실패
    answer = "강의자료에서 찾지 못했습니다.\n\n`kubectl apply -f app.yaml`로 배포하세요 [1]."
    r = judge(case(**NOT_FOUND_CASE), {"answer": answer, "final_sources": [PDF]})
    assert r.checks["not_found_grounded"] and not r.checks["must_not"]


def test_not_found_citation_out_of_range_is_not_grounded():
    answer = "강의자료에서 찾지 못했습니다.\n\n관련 내용입니다 [3]."
    r = judge(case(not_found=True), {"answer": answer, "final_sources": [PDF]})
    assert not r.checks["not_found_grounded"]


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


def test_judge_citation_check():
    base = {"answer": "답 [1]", "final_sources": [PDF]}
    bad = {"ok": False, "checked": 1, "stage": "checked",
           "unsupported": [{"sentence": "답", "citations": [1], "better_citation": None, "reason": "없음"}]}
    r = judge(case(sources=["day5-03.pdf p.11"]), {**base, "guard": {"output_local": {"citations": bad}}})
    assert not r.checks["citation"] and "인용 불일치" in r.notes[0]
    ok = {"ok": True, "checked": 1, "stage": "checked", "unsupported": []}
    # 웹 보완했으면 web 단계 기록 기준
    st = {**base, "guard": {"output_local": {"citations": bad}, "output_web": {"citations": ok}}}
    assert judge(case(sources=["day5-03.pdf p.11"]), st).checks["citation"]
    # 건너뜀·검사 실패는 판정하지 않음
    skipped = {**base, "guard": {"output_local": {"citations": {**ok, "stage": "skipped"}}}}
    assert "citation" not in judge(case(sources=["day5-03.pdf p.11"]), skipped).checks
