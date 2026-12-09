"""PDF 강의자료 RAG: 로드 → 청킹 → 로컬 임베딩 → Chroma 저장, 변경분만 재색인.

- 청크는 페이지 경계를 넘지 않는다(출처 페이지가 하나로 정해지도록).
- 파일별 SHA-256을 `.index/manifest.json`에 기록해 바뀐 파일만 다시 색인한다.
- `search_lectures` 도구는 본문(content)과 출처 목록(artifact)을 함께 돌려준다.

사용법:
    python -m src.rag                 # 변경분 색인
    python -m src.rag --rebuild       # 전체 재색인
    python -m src.rag --query "질문"  # 검색 결과 확인
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool

from src.config import Settings, load_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "lectures"
MANIFEST_NAME = "manifest.json"
# 이보다 글자 수가 적은 페이지는 텍스트가 없는 페이지(스캔본·표지 이미지)로 보고 건너뛴다
MIN_PAGE_CHARS = 20
# e5 계열 모델은 질의·문서 앞에 접두어를 붙여야 성능이 나온다
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "


# ---------------------------------------------------------------------------
# 파일 처리
# ---------------------------------------------------------------------------


def discover_pdfs(data_dir: Path) -> list[Path]:
    """data_dir 아래의 PDF를 재귀로 찾는다 (확장자 대소문자 무시)."""
    if not data_dir.is_dir():
        return []
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pages(path: Path, source: str) -> tuple[list[Document], list[int]]:
    """PDF를 페이지별 Document로 읽는다.

    Returns:
        (텍스트가 있는 페이지 Document 목록, 건너뛴 페이지 번호 목록). 페이지 번호는 1부터.
    """
    from langchain_community.document_loaders import PyMuPDFLoader

    raw_pages = PyMuPDFLoader(str(path), mode="page").load()
    pages: list[Document] = []
    skipped: list[int] = []
    for i, doc in enumerate(raw_pages):
        page_no = int(doc.metadata.get("page", i)) + 1
        text = doc.page_content.strip()
        if len(text) < MIN_PAGE_CHARS:
            skipped.append(page_no)
            continue
        # Chroma 메타데이터는 단순 값만 허용하므로 필요한 것만 남긴다
        pages.append(
            Document(
                page_content=text,
                metadata={"source": source, "page": page_no, "total_pages": len(raw_pages)},
            )
        )
    return pages, skipped


def split_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """페이지 단위로 청킹한다. 각 페이지를 따로 나누므로 청크가 페이지를 넘지 않는다."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for page in pages:
        for i, chunk in enumerate(splitter.split_documents([page])):
            meta = chunk.metadata
            meta["chunk_id"] = f"{meta['source']}::p{meta['page']}::c{i}"
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# 임베딩 / 벡터 저장소
# ---------------------------------------------------------------------------


def make_embeddings(settings: Settings) -> Embeddings:
    """로컬 sentence-transformers 임베딩 (e5 접두어, 정규화)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True, "prompt": E5_PASSAGE_PREFIX},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": E5_QUERY_PREFIX},
    )


def _make_vectorstore(index_dir: Path, embeddings: Embeddings):
    import chromadb
    from langchain_chroma import Chroma

    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(index_dir),
        settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        client=client,
        collection_metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# 색인
# ---------------------------------------------------------------------------


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks_added: int = 0
    skipped_pages: dict[str, list[int]] = field(default_factory=dict)
    seconds: float = 0.0

    def summary(self) -> str:
        skipped = sum(len(v) for v in self.skipped_pages.values())
        return (
            f"추가 {len(self.added)} · 변경 {len(self.updated)} · 삭제 {len(self.removed)} · "
            f"그대로 {len(self.unchanged)} · 실패 {len(self.failed)} | "
            f"새 청크 {self.chunks_added} · 건너뛴 페이지 {skipped} | {self.seconds:.1f}s"
        )


@dataclass
class IndexStats:
    files: int
    chunks: int
    last_updated: str | None


class LectureIndex:
    """PDF 강의자료 색인과 검색."""

    def __init__(self, settings: Settings, embeddings: Embeddings | None = None):
        self.settings = settings
        self._embeddings = embeddings
        self._vectorstore = None

    # -- 내부 -----------------------------------------------------------------

    @property
    def manifest_path(self) -> Path:
        return self.settings.index_dir / MANIFEST_NAME

    @property
    def vectorstore(self):
        if self._vectorstore is None:
            if self._embeddings is None:
                self._embeddings = make_embeddings(self.settings)
            self._vectorstore = _make_vectorstore(self.settings.index_dir, self._embeddings)
        return self._vectorstore

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"files": {}, "last_updated": None}

    def _save_manifest(self, manifest: dict) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _delete_source(self, source: str) -> None:
        ids = self.vectorstore.get(where={"source": source}, include=[])["ids"]
        if ids:
            self.vectorstore.delete(ids=ids)

    def _source_name(self, path: Path) -> str:
        return path.relative_to(self.settings.data_dir).as_posix()

    # -- 공개 API -------------------------------------------------------------

    def sync(self, rebuild: bool = False, progress=None) -> SyncReport:
        """data_dir와 색인을 맞춘다. 바뀐 파일만 다시 색인한다.

        Args:
            rebuild: True면 모든 파일을 다시 색인한다.
            progress: 파일마다 호출되는 콜백 `progress(i, total, source)` (선택).
        """
        start = time.perf_counter()
        report = SyncReport()
        manifest = self._load_manifest()
        known: dict = manifest["files"]

        pdfs = discover_pdfs(self.settings.data_dir)
        current = {self._source_name(p): p for p in pdfs}

        # 사라진 파일 정리
        for source in sorted(set(known) - set(current)):
            self._delete_source(source)
            known.pop(source)
            report.removed.append(source)
            self._save_manifest(manifest)

        for i, (source, path) in enumerate(current.items(), start=1):
            if progress:
                progress(i, len(current), source)
            digest = file_sha256(path)
            entry = known.get(source)
            if entry and entry["sha256"] == digest and not rebuild:
                report.unchanged.append(source)
                continue
            try:
                pages, skipped = load_pages(path, source)
                chunks = split_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
                self._delete_source(source)
                if chunks:
                    self.vectorstore.add_documents(
                        chunks, ids=[c.metadata["chunk_id"] for c in chunks]
                    )
            except Exception as e:  # noqa: BLE001 - 한 파일 실패가 전체를 막지 않게
                logger.exception("색인 실패: %s", source)
                report.failed[source] = f"{type(e).__name__}: {e}"
                continue

            (report.updated if entry else report.added).append(source)
            report.chunks_added += len(chunks)
            if skipped:
                report.skipped_pages[source] = skipped
            known[source] = {
                "sha256": digest,
                "chunks": len(chunks),
                "pages": len(pages) + len(skipped),
                "skipped_pages": skipped,
                "indexed_at": datetime.now().isoformat(timespec="seconds"),
            }
            manifest["last_updated"] = known[source]["indexed_at"]
            self._save_manifest(manifest)

        report.seconds = time.perf_counter() - start
        return report

    def stats(self) -> IndexStats:
        manifest = self._load_manifest()
        files = manifest["files"]
        return IndexStats(
            files=len(files),
            chunks=sum(f["chunks"] for f in files.values()),
            last_updated=manifest.get("last_updated"),
        )

    def search(self, query: str, k: int | None = None) -> list[dict]:
        """질의와 가까운 청크를 찾는다.

        Returns:
            [{"text", "file", "page", "chunk_id", "score"}] — score는 코사인 유사도(높을수록 가까움).
        """
        k = k or self.settings.top_k
        if self.stats().chunks == 0:
            return []
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return [
            {
                "text": doc.page_content,
                "file": doc.metadata["source"],
                "page": doc.metadata["page"],
                "chunk_id": doc.metadata.get("chunk_id"),
                "score": round(1.0 - float(distance), 4),  # 코사인 거리 → 유사도
            }
            for doc, distance in results
        ]


# ---------------------------------------------------------------------------
# LangChain 도구
# ---------------------------------------------------------------------------


def format_hits(hits: list[dict]) -> str:
    """검색 결과를 모델이 읽을 텍스트로 만든다."""
    if not hits:
        return "강의자료에서 관련 내용을 찾지 못했습니다."
    blocks = [
        f"[강의자료 {i}] {h['file']} p.{h['page']} (유사도 {h['score']:.2f})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    ]
    return "\n\n---\n\n".join(blocks)


def make_search_tool(index: LectureIndex) -> BaseTool:
    """`search_lectures` 도구를 만든다.

    content_and_artifact 형식: 모델에는 텍스트(content)를 주고,
    출처 수집 미들웨어는 구조화된 결과(artifact)를 읽는다.
    """

    @tool(response_format="content_and_artifact")
    def search_lectures(query: str) -> tuple[str, list[dict]]:
        """강의자료 PDF에서 질문과 관련된 내용을 검색한다.

        개념·이론·강의 내용에 대한 질문이면 가장 먼저 사용한다.
        결과에는 파일명과 페이지가 포함되며, 답변에 출처로 인용해야 한다.

        Args:
            query: 검색할 내용 (한국어 또는 영어 문장/키워드)
        """
        hits = index.search(query)
        artifact = [{k: v for k, v in h.items() if k != "text"} for h in hits]
        return format_hits(hits), artifact

    return search_lectures


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PDF 강의자료 색인·검색")
    parser.add_argument("--rebuild", action="store_true", help="모든 파일을 다시 색인")
    parser.add_argument("--query", help="색인 후 검색해 볼 질문")
    parser.add_argument("-k", type=int, default=None, help="검색 결과 수")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    index = LectureIndex(settings)

    print(f"데이터 폴더: {settings.data_dir}")
    print(f"임베딩 모델: {settings.embedding_model} (처음 실행 시 내려받기)")

    def progress(i: int, total: int, source: str) -> None:
        print(f"  [{i}/{total}] {source}", flush=True)

    report = index.sync(rebuild=args.rebuild, progress=progress)
    print("색인 결과:", report.summary())
    for source, error in report.failed.items():
        print(f"  실패: {source} - {error}")
    for source, pages in report.skipped_pages.items():
        print(f"  건너뛴 페이지(텍스트 없음): {source} {pages}")
    stats = index.stats()
    print(f"현재 색인: PDF {stats.files}개 · 청크 {stats.chunks}개 · 마지막 갱신 {stats.last_updated}")

    if args.query:
        print(f"\n검색: {args.query}")
        for i, hit in enumerate(index.search(args.query, args.k), start=1):
            preview = " ".join(hit["text"].split())[:120]
            print(f"  {i}. {hit['file']} p.{hit['page']} (유사도 {hit['score']:.3f}) {preview}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
