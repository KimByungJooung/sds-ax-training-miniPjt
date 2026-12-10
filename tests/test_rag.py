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
    """페이지별 텍스트로 PDF를 만든다. 빈 문자열이면 빈 페이지.

    한글이 깨지지 않도록 PyMuPDF 내장 CJK 글꼴(korea)을 쓴다 (기본 Helvetica는 한글이 ???로 저장됨).
    """
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11, fontname="korea")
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
        # 기존 테스트는 벡터 검색 기준. 하이브리드·재랭킹은 아래에서 따로 검증한다
        search_mode="vector",
        rerank_candidates=10,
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


# --- 하이브리드 검색 + 재랭킹 -----------------------------------------------

from src.rag import format_hits, korean_tokenizer  # noqa: E402


class ZeroEmbeddings(Embeddings):
    """모든 텍스트를 같은 벡터로 만드는 임베딩 — 벡터 검색이 아무것도 구별하지 못하는 상황을 흉내 낸다."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


KO_PAGES = [
    "연차 휴가는 1년에 15일이 주어지며 남은 연차는 다음 해로 이월할 수 있습니다.",
    "출장 신청은 TR-102 양식으로 제출하고 팀장 승인을 받아야 합니다.",
    "ToolCallLimitMiddleware는 에이전트의 도구 호출 횟수를 제한하는 미들웨어입니다.",
    "점심 식대는 하루 1만원까지 지원하며 영수증을 첨부해야 합니다.",
]


@pytest.fixture
def ko_index(settings):
    """한 페이지에 한 주제씩 든 한국어 PDF 하나를 색인한다 (벡터는 구별 불가)."""
    make_pdf(settings.data_dir / "rules.pdf", KO_PAGES)

    def build(mode: str, reranker=None, **overrides):
        s = replace(settings, search_mode=mode, top_k=2, **overrides)
        idx = LectureIndex(s, embeddings=ZeroEmbeddings(), reranker=reranker)
        idx.sync()
        return idx

    return build


def test_korean_tokenizer_keeps_nouns_and_identifiers():
    tokens = korean_tokenizer("출장 신청은 TR-102 양식으로 제출하고 ToolCallLimitMiddleware를 씁니다")
    assert "출장" in tokens and "양식" in tokens
    assert "tr" in tokens and "102" in tokens
    assert "toolcalllimitmiddleware" in tokens
    assert "은" not in tokens and "으로" not in tokens  # 조사는 버린다


def test_hybrid_finds_identifier_that_vector_misses(ko_index):
    query = "TR-102 양식은 어디에 내?"
    # 벡터가 모든 청크를 같게 보면 정답이 1위라는 보장이 없다
    idx = ko_index("hybrid")
    hits = idx.search(query)
    assert hits[0]["page"] == 2 and hits[0]["method"] == "hybrid"
    # 클래스 이름처럼 정확한 식별자도 BM25로 찾는다
    assert idx.search("ToolCallLimitMiddleware 설정")[0]["page"] == 3


def test_rerank_reorders_and_filters(ko_index):
    def fake_reranker(query, texts):
        # "이월"이 든 청크를 가장 관련 높게, 식대는 기준 미만으로
        return [0.95 if "이월" in t else (0.05 if "식대" in t else 0.5) for t in texts]

    idx = ko_index("hybrid_rerank", reranker=fake_reranker, rerank_min_score=0.1)
    hits = idx.search("연차 이월 규정")
    assert hits[0]["page"] == 1 and hits[0]["score"] == 0.95 and hits[0]["method"] == "hybrid_rerank"
    assert len(hits) == 2  # top_k
    all_hits = idx.search("연차 이월 규정", k=10)
    assert all(h["page"] != 4 for h in all_hits)  # 기준 미만(식대) 제외


def test_rerank_threshold_can_return_nothing(ko_index):
    idx = ko_index("hybrid_rerank", reranker=lambda q, texts: [0.01] * len(texts), rerank_min_score=0.2)
    assert idx.search("김치찌개 끓이는 법") == []


def test_rerank_receives_hybrid_candidates(ko_index):
    seen = {}

    def spy(query, texts):
        seen["query"], seen["n"] = query, len(texts)
        return [0.5] * len(texts)

    ko_index("hybrid_rerank", reranker=spy).search("출장 양식")
    assert seen["query"] == "출장 양식" and seen["n"] >= 2  # 재랭킹 전 후보는 top_k보다 많다


def test_bm25_rebuilt_after_sync(settings, ko_index):
    idx = ko_index("hybrid")
    assert idx.search("출장 TR-102")[0]["page"] == 2
    make_pdf(settings.data_dir / "new.pdf", ["사내 동호회 활동비는 분기별로 지급합니다."])
    idx.sync()
    assert idx.search("동호회 활동비")[0]["file"] == "new.pdf"


def test_mode_override_and_invalid_mode(ko_index):
    idx = ko_index("hybrid")
    assert idx.search("출장", mode="vector")[0]["method"] == "vector"
    with pytest.raises(ValueError):
        idx.search("출장", mode="magic")


def test_format_hits_labels_score_by_method():
    hit = {"file": "a.pdf", "page": 1, "text": "x", "score": 0.91}
    assert "관련도 0.91" in format_hits([{**hit, "method": "hybrid_rerank"}])
    assert "유사도 0.91" in format_hits([{**hit, "method": "vector"}])
