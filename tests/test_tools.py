"""web_search 도구 테스트: Tavily는 모킹하고 실제 API를 부르지 않는다."""

from __future__ import annotations

import dataclasses

import pytest

from src.config import load_settings
from src.tools import NO_RESULT_MESSAGE, is_allowed_url, make_web_search_tool

ALLOWED = ("docs.python.org", "langchain.com")


@pytest.fixture
def settings(tmp_path):
    s = load_settings(env_file=tmp_path / "none.env", toml_file=tmp_path / "none.toml")
    return dataclasses.replace(s, tavily_api_key="", allowed_domains=ALLOWED)


class FakeTavily:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    async def ainvoke(self, args):
        self.calls.append(args)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _result(url, title="T", content="본문"):
    return {"url": url, "title": title, "content": content, "score": 0.9}


async def _call(tool, query="q"):
    msg = await tool.ainvoke({"type": "tool_call", "id": "1", "name": "web_search", "args": {"query": query}})
    return msg.content, msg.artifact


def test_no_key_returns_none(settings):
    assert make_web_search_tool(settings) is None


def test_only_query_argument(settings):
    tool = make_web_search_tool(settings, client=FakeTavily({"results": []}))
    assert tool.name == "web_search"
    # 모델이 include_domains 등을 바꿀 수 없도록 query만 노출
    assert set(tool.args) == {"query"}


async def test_filters_disallowed_domains(settings):
    fake = FakeTavily(
        {
            "results": [
                _result("https://docs.python.org/3/library/re.html", "re"),
                _result("https://evil.example.com/page", "evil"),
                _result("https://python.langchain.com/docs/x", "lc"),
            ]
        }
    )
    tool = make_web_search_tool(settings, client=fake)
    content, artifact = await _call(tool, "regex")
    assert fake.calls == [{"query": "regex"}]
    assert [a["url"] for a in artifact] == [
        "https://docs.python.org/3/library/re.html",
        "https://python.langchain.com/docs/x",
    ]
    assert set(artifact[0]) == {"url", "title", "content"}
    assert "### re" in content and "evil.example.com" not in content
    assert "[웹 1]" not in content  # 인용 번호와 헷갈리는 자체 번호는 붙이지 않는다


async def test_empty_results(settings):
    tool = make_web_search_tool(settings, client=FakeTavily({"results": []}))
    content, artifact = await _call(tool)
    assert content == NO_RESULT_MESSAGE and artifact == []


async def test_error_is_message(settings):
    tool = make_web_search_tool(settings, client=FakeTavily(RuntimeError("boom")))
    content, artifact = await _call(tool)
    assert "오류" in content and artifact == []


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://docs.python.org/3/", True),
        ("https://DOCS.PYTHON.ORG/3/", True),
        ("https://python.langchain.com/docs", True),  # 하위 도메인
        ("https://langchain.com", True),
        ("https://evil-docs.python.org.com/", False),
        ("https://notlangchain.com/", False),
        ("https://docs.python.org.evil.com/", False),
        ("not a url", False),
        ("", False),
    ],
)
def test_is_allowed_url(url, ok):
    assert is_allowed_url(url, ALLOWED) is ok


def test_real_tool_built_with_key(settings):
    s = dataclasses.replace(settings, tavily_api_key="tvly-FAKE-FOR-TEST")
    tool = make_web_search_tool(s)
    assert tool is not None and set(tool.args) == {"query"}
