"""RAG 테스트. 실제 임베딩 모델 대신 단어 기반 가짜 임베딩을 써서 빠르고 결정적으로 검증한다."""

import hashlib
import math
import re
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.rag import LectureIndex, discover_pdfs, load_pages, make_search_tool, split_pages


class BagOfWordsEmbeddings(Embeddings):
    """단어를 해시해 벡터 위치에 더하는 가짜 임베딩. 같은 단어가 많을수록 가깝다."""

    dim = 256

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def make_pdf(path: Path, pages: list[str]) -> Path:
    """페이지별 텍스트로 PDF를 만든다. 빈 문자열이면 빈 페이지."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


LANGGRAPH_PAGE = (
    "LangGraph builds stateful agents as graphs. A StateGraph has nodes and edges. "
    "Use interrupt to pause the graph for human approval and resume it with Command."
)
RAG_PAGE = (
    "Retrieval augmented generation splits documents into chunks, embeds them, "
    "stores vectors in a vector database such as Chroma, and retrieves relevant chunks."
)
MCP_PAGE = (
    "The Model Context Protocol lets a server expose tools to clients. "
    "FastMCP makes it easy to write an MCP server with stdio transport."
)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        code_root=None,
        aws_access_key_id="",
        aws_secret_access_key="",
        aws_region="",
        bedrock_model_id="",
        bedrock_guard_model_id="",
        tavily_api_key="",
        langfuse_public_key="",
        langfuse_secret_key="",
        langfuse_host="",
        top_k=3,
        chunk_size=200,
        chunk_overlap=30,
        data_dir=tmp_path / "data",
        index_dir=tmp_path / ".index",
    )


@pytest.fixture
def index(settings) -> LectureIndex:
    return LectureIndex(settings, embeddings=BagOfWordsEmbeddings())


# --- 파일 처리 ---------------------------------------------------------------


def test_discover_pdfs_recursive_and_case_insensitive(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["x" * 30])
    make_pdf(tmp_path / "sub" / "B.PDF", ["y" * 30])
    (tmp_path / "note.txt").write_text("not pdf")
    found = [p.name for p in discover_pdfs(tmp_path)]
    assert found == ["a.pdf", "B.PDF"]


def test_load_pages_skips_textless_pages(tmp_path):
    pdf = make_pdf(tmp_path / "l.pdf", [LANGGRAPH_PAGE, "", RAG_PAGE])
    pages, skipped = load_pages(pdf, "l.pdf")
    assert [p.metadata["page"] for p in pages] == [1, 3]
    assert skipped == [2]
    assert set(pages[0].metadata) == {"source", "page", "total_pages"}


def test_chunks_never_cross_pages(tmp_path):
    long_text = " ".join(["graph node edge state"] * 40)
    pdf = make_pdf(tmp_path / "l.pdf", [long_text, RAG_PAGE])
    pages, _ = load_pages(pdf, "l.pdf")
    chunks = split_pages(pages, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 2
    for c in chunks:
        assert c.metadata["page"] in (1, 2)
        assert c.metadata["chunk_id"].startswith(f"l.pdf::p{c.metadata['page']}::c")
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


# --- 색인 ----------------------------------------------------------------------


def test_sync_indexes_and_search_returns_source_page(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE, RAG_PAGE])
    make_pdf(settings.data_dir / "day2.pdf", [MCP_PAGE])

    report = index.sync()
    assert sorted(report.added) == ["day1.pdf", "day2.pdf"]
    assert report.chunks_added >= 3
    assert index.stats().files == 2

    hits = index.search("how to pause the graph with interrupt and resume")
    assert hits[0]["file"] == "day1.pdf"
    assert hits[0]["page"] == 1
    assert 0 <= hits[0]["score"] <= 1

    hits = index.search("MCP server tools stdio")
    assert (hits[0]["file"], hits[0]["page"]) == ("day2.pdf", 1)


def test_sync_only_reindexes_changed_files(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE])
    make_pdf(settings.data_dir / "day2.pdf", [MCP_PAGE])
    index.sync()

    # 변경 없음
    report = index.sync()
    assert sorted(report.unchanged) == ["day1.pdf", "day2.pdf"]
    assert report.added == report.updated == []

    # day1 내용 변경
    make_pdf(settings.data_dir / "day1.pdf", [RAG_PAGE])
    report = index.sync()
    assert report.updated == ["day1.pdf"]
    assert report.unchanged == ["day2.pdf"]
    # 옛 내용은 사라지고 새 내용이 검색된다
    texts = [h["text"] for h in index.search("chunks embeds vector database", k=5)]
    assert any("Retrieval augmented" in t for t in texts)
    assert not any("StateGraph" in t for t in texts)


def test_sync_removes_deleted_files(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE])
    make_pdf(settings.data_dir / "day2.pdf", [MCP_PAGE])
    index.sync()

    (settings.data_dir / "day2.pdf").unlink()
    report = index.sync()
    assert report.removed == ["day2.pdf"]
    assert index.stats().files == 1
    assert all(h["file"] == "day1.pdf" for h in index.search("MCP server", k=5))


def test_new_file_is_searchable_immediately(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE])
    index.sync()
    make_pdf(settings.data_dir / "day3.pdf", [MCP_PAGE])
    report = index.sync()
    assert report.added == ["day3.pdf"]
    assert index.search("FastMCP stdio server")[0]["file"] == "day3.pdf"


def test_rebuild_reindexes_everything(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE])
    index.sync()
    report = index.sync(rebuild=True)
    assert report.updated == ["day1.pdf"]
    assert index.stats().chunks == report.chunks_added


def test_index_persists_across_instances(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE])
    index.sync()
    reopened = LectureIndex(settings, embeddings=BagOfWordsEmbeddings())
    assert reopened.stats().files == 1
    assert reopened.search("StateGraph nodes edges")[0]["file"] == "day1.pdf"


def test_empty_index_search_returns_nothing(index):
    assert index.search("anything") == []


def test_broken_pdf_reported_without_stopping(settings, index):
    make_pdf(settings.data_dir / "good.pdf", [LANGGRAPH_PAGE])
    (settings.data_dir / "broken.pdf").write_bytes(b"not a real pdf")
    report = index.sync()
    assert "broken.pdf" in report.failed
    assert report.added == ["good.pdf"]


# --- 도구 ----------------------------------------------------------------------


def test_search_tool_returns_content_and_artifact(settings, index):
    make_pdf(settings.data_dir / "day1.pdf", [LANGGRAPH_PAGE, RAG_PAGE])
    index.sync()
    search_lectures = make_search_tool(index)

    assert search_lectures.name == "search_lectures"
    msg = search_lectures.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": "search_lectures",
            "args": {"query": "interrupt resume graph"},
        }
    )
    assert "day1.pdf p.1" in msg.content
    assert msg.artifact[0] == {**msg.artifact[0], "file": "day1.pdf", "page": 1}
    assert "text" not in msg.artifact[0]


def test_search_tool_reports_no_results(index):
    msg = make_search_tool(index).invoke(
        {"type": "tool_call", "id": "c", "name": "search_lectures", "args": {"query": "x"}}
    )
    assert "찾지 못했습니다" in msg.content
    assert msg.artifact == []
