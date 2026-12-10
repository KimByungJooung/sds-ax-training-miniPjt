"""테스트 공용 가짜 모델·도구 (실제 Bedrock·도구를 부르지 않는다)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class FakeToolModel(GenericFakeChatModel):
    """도구 바인딩을 지원하는 가짜 모델. 받은 메시지를 기록한다."""

    seen: list = []

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def fake_model(*responses: AIMessage) -> FakeToolModel:
    m = FakeToolModel(messages=iter(responses))
    m.seen = []
    return m


def call(name: str, args: dict, id: str) -> dict:
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


# -- 가짜 도구 (실제 도구와 같은 이름·결과 형식) ----------------------------


@tool(response_format="content_and_artifact")
def search_lectures(query: str) -> tuple[str, list[dict]]:
    """강의자료 검색"""
    hits = [
        {"file": "day1.pdf", "page": 3, "score": 0.9, "excerpt": "RAG는 검색 증강 생성이다."},
        {"file": "day2.pdf", "page": 7, "score": 0.8, "excerpt": "청크는 문서를 나눈 조각이다."},
    ]
    return "[강의자료 1] day1.pdf p.3\nRAG는...\n\n---\n\n[강의자료 2] day2.pdf p.7\n청크는...", hits


@tool
def read_code_file(path: str) -> str:
    """코드 읽기"""
    return f"{path} (L1-3 / 전체 3줄)\n1| def train():\n2|     pass\n3| "


@tool
def list_code_tree(path: str = ".") -> str:
    """트리"""
    return "./\n  train.py"


@tool(response_format="content_and_artifact")
def web_search(query: str) -> tuple[str, list[dict]]:
    """웹 검색"""
    r = [{"url": "https://docs.python.org/3/", "title": "Python docs", "content": "..."}]
    return "[웹 1] Python docs\nhttps://docs.python.org/3/\n...", r


LOCAL_TOOLS = [search_lectures, read_code_file, list_code_tree]
