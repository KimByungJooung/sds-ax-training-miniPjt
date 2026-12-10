"""에이전트 + 미들웨어 테스트: 가짜 모델로 실제 Bedrock을 부르지 않는다."""

from __future__ import annotations

import dataclasses

import pytest
from fakes import LOCAL_TOOLS, call, fake_model, web_search
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import LOCAL_PROMPT, WEB_PROMPT, build_agents
from src.config import load_settings
from src.middleware import (
    ordered_sources,
    citation_footer,
    extract_sources,
    parse_code_read,
    parse_grep,
    timing_summary,
)
from src.sources import (
    CodeSource,
    from_dict,
    PdfSource,
    WebSource,
    find_citations,
    format_source_list,
    number_sources,
    to_dict,
)


@pytest.fixture
def settings(tmp_path):
    s = load_settings(env_file=tmp_path / "none.env", toml_file=tmp_path / "none.toml")
    return dataclasses.replace(s, model_call_limit=10, tool_call_limit=8)


def tool_names(agent) -> set[str]:
    return set(agent.get_graph().nodes["tools"].data.tools_by_name)


# -- 에이전트 구성 ------------------------------------------------------------


def test_local_agent_has_no_web_search(settings):
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=web_search, model=fake_model())
    assert "web_search" not in tool_names(agents.local)
    assert "web_search" in tool_names(agents.web)
    assert agents.for_phase("local") is agents.local
    assert agents.for_phase("web") is agents.web


def test_no_web_agent_without_tavily(settings):
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=None, model=fake_model())
    assert agents.web is None
    with pytest.raises(RuntimeError):
        agents.for_phase("web")


def test_prompts():
    assert "찾지 못했습니다" in LOCAL_PROMPT and "web_search" not in LOCAL_PROMPT
    assert "web_search" in WEB_PROMPT


# -- 도구 호출 + 출처 수집 ----------------------------------------------------


async def test_tool_call_collects_sources(settings):
    model = fake_model(
        AIMessage("", tool_calls=[call("search_lectures", {"query": "RAG"}, "c1")]),
        AIMessage("RAG는 검색 증강 생성이다 [1]. 청크 크기도 중요하다 [2]."),
    )
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("RAG가 뭐야?")]})

    assert [from_dict(s) for s in result["sources"]] == [PdfSource("day1.pdf", 3), PdfSource("day2.pdf", 7)]
    assert result["sources"][0]["excerpt"] == "RAG는 검색 증강 생성이다."  # 인용 검사용 본문
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    # 모델이 본 도구 결과에 인용 번호표가 붙어 있다
    assert "[1] day1.pdf p.3 · [2] day2.pdf p.7" in tool_msg.content
    assert result["messages"][-1].content.startswith("RAG는")
    # 2번째 모델 호출에서 번호표를 봤다
    assert any("[인용 번호]" in str(m.content) for m in model.seen[1])


async def test_numbers_continue_across_calls_and_parallel(settings):
    model = fake_model(
        # 한 응답에서 두 도구 동시 호출
        AIMessage(
            "",
            tool_calls=[
                call("search_lectures", {"query": "a"}, "c1"),
                call("read_code_file", {"path": "train.py"}, "c2"),
            ],
        ),
        AIMessage("", tool_calls=[call("read_code_file", {"path": "utils.py"}, "c3")]),
        AIMessage("답 [1][3][4]"),
    )
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})

    footers = {
        m.tool_call_id: m.content.split("[인용 번호]")[1] for m in result["messages"] if isinstance(m, ToolMessage)
    }
    numbers = []
    for f in footers.values():
        numbers += [int(x) for x in __import__("re").findall(r"\[(\d+)\]", f)]
    assert sorted(numbers) == [1, 2, 3, 4]  # 겹치지 않고 이어진다
    assert len(result["sources"]) == 4
    # 위치가 같으면 같은 출처 (excerpt는 비교에서 빠짐), excerpt에는 읽은 줄이 들어 있다
    assert from_dict(result["sources"][3]) == CodeSource("utils.py", 1, 3)
    assert "def train" in result["sources"][3]["excerpt"]
    assert "[4] utils.py L1-3" in footers["c3"]


async def test_tool_without_sources_untouched(settings):
    model = fake_model(
        AIMessage("", tool_calls=[call("list_code_tree", {}, "c1")]),
        AIMessage(f"찾지 못했습니다"),
    )
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "[인용 번호]" not in tool_msg.content
    assert result.get("sources", []) == []


async def test_web_agent_collects_web_source(settings):
    model = fake_model(
        AIMessage("", tool_calls=[call("web_search", {"query": "re"}, "c1")]),
        AIMessage("공식 문서에 따르면 [1]"),
    )
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=web_search, model=model)
    result = await agents.web.ainvoke({"messages": [HumanMessage("q")]})
    assert [from_dict(s) for s in result["sources"]] == [WebSource("https://docs.python.org/3/", "Python docs")]
    assert result["sources"][0]["excerpt"]  # 웹 결과 content


# -- 타이밍 -------------------------------------------------------------------


async def test_timings_recorded(settings):
    model = fake_model(
        AIMessage("", tool_calls=[call("search_lectures", {"query": "a"}, "c1")]),
        AIMessage("답 [1]"),
    )
    agents = build_agents(settings, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})
    kinds = [(t["type"], t.get("name")) for t in result["timings"]]
    assert kinds.count(("tool", "search_lectures")) == 1
    assert sum(1 for k, _ in kinds if k == "model") == 2
    summary = timing_summary(result["timings"])
    assert summary["model_calls"] == 2 and summary["tool_calls"] == 1


# -- 호출 제한 ----------------------------------------------------------------


async def test_tool_call_limit(settings):
    s = dataclasses.replace(settings, tool_call_limit=2)
    calls = [AIMessage("", tool_calls=[call("list_code_tree", {}, f"c{i}")]) for i in range(5)]
    model = fake_model(*calls, AIMessage("끝"))
    agents = build_agents(s, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    executed = [m for m in tool_msgs if m.status != "error"]
    assert len(executed) == 2  # 3번째부터는 실행되지 않음


async def test_model_call_limit(settings):
    s = dataclasses.replace(settings, model_call_limit=3, tool_call_limit=100)
    calls = [AIMessage("", tool_calls=[call("list_code_tree", {}, f"c{i}")]) for i in range(10)]
    model = fake_model(*calls)
    agents = build_agents(s, local_tools=LOCAL_TOOLS, web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})
    assert len(model.seen) == 3  # 모델은 3번까지만 호출됨
    assert sum(1 for t in result["timings"] if t["type"] == "model") == 3


# -- 출처 파싱 ----------------------------------------------------------------


def test_parse_code_read_lines_and_cells():
    assert parse_code_read("w3/train.py (L10-25 / 전체 80줄)\n10| x") == [CodeSource("w3/train.py", 10, 25)]
    nb = "lab2.ipynb (L1-9 / 전체 9줄)\n1| [cell 1] (markdown)\n2| # t\n3| \n4| [cell 2] (code)\n5| x=1"
    assert parse_code_read(nb) == [CodeSource("lab2.ipynb", cell=1), CodeSource("lab2.ipynb", cell=2)]
    # 셀 헤더가 범위 안에 없으면 줄 번호로
    assert parse_code_read("lab2.ipynb (L5-5 / 전체 9줄)\n5| x=1") == [CodeSource("lab2.ipynb", 5, 5)]
    assert parse_code_read("오류: 파일이 없습니다: x") == []
    assert parse_code_read("권한·계정 정보 파일이라 열람할 수 없습니다") == []


def test_parse_grep():
    text = "train.py:6: def train(\nutils/h.py:1: def load()\n(결과 50건에서 잘림)"
    assert parse_grep(text) == [CodeSource("train.py", 6, 6), CodeSource("utils/h.py", 1, 1)]


def test_extract_sources_mcp_content_blocks():
    msg = ToolMessage(content=[{"type": "text", "text": "a.py (L1-2 / 전체 2줄)\n1| x"}], tool_call_id="1")
    assert extract_sources("read_code_file", msg) == [CodeSource("a.py", 1, 2)]
    err = ToolMessage(content="boom", tool_call_id="1", status="error")
    assert extract_sources("read_code_file", err) == []


def test_citation_footer():
    footer = citation_footer([PdfSource("a.pdf", 1), CodeSource("b.py", 3, 4)], start=5)
    assert "[5] a.pdf p.1 · [6] b.py L3-4" in footer


# -- 출처 표시·번호 다시 매기기 (finalize에서 사용) ----------------------------


def test_source_labels():
    assert PdfSource("강의자료.pdf", 12).label() == "강의자료.pdf p.12"
    assert CodeSource("week3/train.py", 10, 25).label() == "week3/train.py L10-25"
    assert CodeSource("lab2.ipynb", cell=4).label() == "lab2.ipynb cell 4"
    assert WebSource("https://x.org", "X").label() == "X (https://x.org)"
    # 제목이 URL이면 중복해서 보여 주지 않는다
    assert WebSource("https://x.org/a", "https://x.org/a/").label() == "https://x.org/a"
    assert WebSource("https://x.org/a", "").label() == "https://x.org/a"


def test_number_sources_dedupe_and_renumber():
    sources = [
        to_dict(PdfSource("a.pdf", 1)),  # 1
        to_dict(PdfSource("b.pdf", 2)),  # 2 (인용 안 됨)
        to_dict(PdfSource("a.pdf", 1)),  # 3 (1과 같음)
        to_dict(CodeSource("t.py", 1, 3)),  # 4
    ]
    answer, final = number_sources("코드 [4]와 개념 [3], 다시 [1, 4]. `arr[1]`은 코드.", sources)
    assert answer == "코드 [1]와 개념 [2], 다시 [2, 1]. `arr[1]`은 코드."
    assert final == [to_dict(CodeSource("t.py", 1, 3)), to_dict(PdfSource("a.pdf", 1))]
    assert format_source_list(final) == "[1] 💻 t.py L1-3\n[2] 📄 a.pdf p.1"
    assert format_source_list([to_dict(WebSource("https://x.org", "X"))]) == "[1] 🌐 X (https://x.org)"


def test_number_sources_collapses_adjacent_duplicates():
    sources = [to_dict(PdfSource("a.pdf", 6)), to_dict(PdfSource("a.pdf", 6))]
    answer, final = number_sources("효율적입니다[1][2].", sources)
    assert answer == "효율적입니다[1]."
    assert len(final) == 1


def test_find_citations_skips_code():
    text = "근거 [1], [2, 3]\n```python\nx[0] = y[1]\n```\n끝 [7]"
    assert find_citations(text) == [1, 2, 3, 7]


def test_excerpts_from_code_results_and_limit():
    from src.middleware import parse_code_read, parse_grep

    text = "a.py (L1-3 / 전체 3줄)\n1| x = 1\n2| y = 2\n3| z = 3"
    assert parse_code_read(text)[0].excerpt == "1| x = 1\n2| y = 2\n3| z = 3"
    assert parse_code_read(text, excerpt_chars=5)[0].excerpt == "1| x "
    nb = "n.ipynb (L1-4 / 전체 4줄)\n1| [cell 1] (code)\n2| import os\n3| [cell 2] (markdown)\n4| # 제목"
    cells = parse_code_read(nb)
    assert [(c.cell, c.excerpt) for c in cells] == [(1, "1| [cell 1] (code)\n2| import os"), (2, "3| [cell 2] (markdown)\n4| # 제목")]
    assert parse_grep("a.py:7: def train():")[0].excerpt == "a.py:7: def train():"


async def test_parallel_calls_finishing_out_of_order_keep_footer_numbers(settings):
    """실제 q08에서 발견한 버그의 재현.

    한 응답에서 느린 검색과 빠른 코드 읽기를 동시에 부르면, 먼저 끝난 코드 읽기가 [1]을 받고
    검색이 [2]~를 받는다. 그런데 상태에는 호출 순서(검색 먼저)로 쌓여, 목록 위치와 번호표가 어긋났다.
    ordered_sources()로 정렬하면 i번째 출처가 번호표의 [i+1]과 같아야 한다.
    """
    import asyncio

    from langchain_core.tools import tool

    from src.middleware import ordered_sources
    from src.sources import label

    @tool(response_format="content_and_artifact")
    async def search_lectures(query: str) -> tuple[str, list[dict]]:
        """느린 강의자료 검색"""
        await asyncio.sleep(0.2)
        hits = [{"file": "slow.pdf", "page": 1, "excerpt": "a"}, {"file": "slow.pdf", "page": 2, "excerpt": "b"}]
        return "### slow.pdf p.1\na\n\n### slow.pdf p.2\nb", hits

    @tool
    async def read_code_file(path: str) -> str:
        """빠른 코드 읽기"""
        return f"{path} (L1-1 / 전체 1줄)\n1| x = 1"

    model = fake_model(
        AIMessage(
            "",
            tool_calls=[call("search_lectures", {"query": "a"}, "s1"), call("read_code_file", {"path": "f.py"}, "r1")],
        ),
        AIMessage("답 [1]"),
    )
    agents = build_agents(settings, local_tools=[search_lectures, read_code_file], web_tool=None, model=model)
    result = await agents.local.ainvoke({"messages": [HumanMessage("q")]})

    footer_map = {}  # 번호 → 번호표에 적힌 이름
    for m in result["messages"]:
        if isinstance(m, ToolMessage) and "[인용 번호]" in str(m.content):
            for n, name in __import__("re").findall(r"\[(\d+)\] ([^·\n']+?)(?= ·|'|$)", str(m.content).split("[인용 번호]")[1]):
                footer_map[int(n)] = name.strip()
    assert footer_map[1] == "f.py L1"  # 먼저 끝난 코드 읽기가 [1]
    ordered = ordered_sources(result["sources"])
    assert [label(s) for s in ordered] == [footer_map[i] for i in range(1, len(ordered) + 1)]


def test_ordered_sources_keeps_seeded_sources_first():
    seeded = [{"kind": "pdf", "file": "old.pdf", "page": 1}]  # 웹 단계에 넘겨받은 직전 출처 (n 없음)
    new = [{"kind": "web", "url": "https://b", "title": "", "n": 3}, {"kind": "web", "url": "https://a", "title": "", "n": 2}]
    assert [s.get("url", s.get("file")) for s in ordered_sources(seeded + new)] == ["old.pdf", "https://a", "https://b"]
