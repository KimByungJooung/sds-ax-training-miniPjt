"""설정 로드: 비밀값과 경로는 .env, 사용자 수정용 값은 config.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 출력·로그에서 값을 가려야 하는 필드
_SECRET_FIELDS = {
    "aws_access_key_id",
    "aws_secret_access_key",
    "tavily_api_key",
    "langfuse_public_key",
    "langfuse_secret_key",
}


class ConfigError(Exception):
    """필수 설정이 없거나 잘못되었을 때."""


@dataclass(frozen=True)
class Settings:
    # .env
    code_root: Path | None
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str
    bedrock_model_id: str
    bedrock_guard_model_id: str
    tavily_api_key: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str
    # config.toml
    embedding_model: str = "intfloat/multilingual-e5-base"
    top_k: int = 6
    chunk_size: int = 800
    chunk_overlap: int = 150
    # 검색 방식: "vector" | "hybrid" | "hybrid_rerank"
    search_mode: str = "hybrid_rerank"
    bm25_weight: float = 0.5  # 하이브리드에서 BM25 비중 (벡터 = 1 - bm25_weight)
    rerank_candidates: int = 6  # 검색기마다 가져올 후보 수 (재랭킹 전)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_min_score: float = 0.1  # 재랭커 점수(0~1)가 이보다 낮은 청크는 버림
    rerank_max_length: int = 512  # 재랭커 입력(질문+청크) 최대 토큰 수. 짧을수록 빠름
    bedrock_read_timeout: int = 300  # 초. botocore 기본 60초는 긴 답변에 짧음
    bedrock_connect_timeout: int = 10
    bedrock_max_attempts: int = 3
    model_call_limit: int = 10
    tool_call_limit: int = 8
    output_guard_retries: int = 1
    citation_check: bool = True  # 인용 정확성 검사 (가드 모델)
    citation_max_claims: int = 20
    citation_excerpt_chars: int = 1500
    allowed_domains: tuple[str, ...] = ()
    extra_sensitive_patterns: tuple[str, ...] = ()
    # 경로
    data_dir: Path = field(default=PROJECT_ROOT / "data")
    index_dir: Path = field(default=PROJECT_ROOT / ".index")

    @property
    def web_available(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def code_root_available(self) -> bool:
        return self.code_root is not None and self.code_root.is_dir()

    def require_bedrock(self) -> None:
        """Bedrock 호출에 필요한 값이 모두 있는지 확인한다."""
        missing = [
            name
            for name, value in (
                ("AWS_DEFAULT_REGION", self.aws_region),
                ("BEDROCK_MODEL_ID", self.bedrock_model_id),
                ("BEDROCK_GUARD_MODEL_ID", self.bedrock_guard_model_id),
            )
            if not value
        ]
        if missing:
            raise ConfigError(f".env에 다음 값이 비어 있습니다: {', '.join(missing)}")

    def __repr__(self) -> str:  # 비밀값이 로그에 찍히지 않도록 가린다
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in _SECRET_FIELDS:
                value = "***" if value else ""
            parts.append(f"{f.name}={value!r}")
        return f"Settings({', '.join(parts)})"

    __str__ = __repr__


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def load_settings(
    env_file: Path | None = None,
    toml_file: Path | None = None,
) -> Settings:
    """`.env`와 `config.toml`을 읽어 Settings를 만든다.

    `.env` 값은 환경변수로 올려 boto3 등이 자동으로 읽을 수 있게 한다.
    이미 설정된 환경변수는 덮어쓰지 않는다.
    """
    env_file = env_file or PROJECT_ROOT / ".env"
    toml_file = toml_file or PROJECT_ROOT / "config.toml"

    if env_file.exists():
        load_dotenv(env_file, override=False)

    toml: dict = {}
    if toml_file.exists():
        with toml_file.open("rb") as f:
            toml = tomllib.load(f)
    rag = toml.get("rag", {})
    agent = toml.get("agent", {})
    web = toml.get("web", {})
    code = toml.get("code", {})
    guard = toml.get("guard", {})
    bedrock = toml.get("bedrock", {})

    code_root_raw = _env("CODE_ROOT")

    return Settings(
        code_root=Path(code_root_raw) if code_root_raw else None,
        aws_access_key_id=_env("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=_env("AWS_SECRET_ACCESS_KEY"),
        aws_region=_env("AWS_DEFAULT_REGION"),
        bedrock_model_id=_env("BEDROCK_MODEL_ID"),
        bedrock_guard_model_id=_env("BEDROCK_GUARD_MODEL_ID"),
        tavily_api_key=_env("TAVILY_API_KEY"),
        langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
        langfuse_host=_env("LANGFUSE_HOST"),
        embedding_model=rag.get("embedding_model", "intfloat/multilingual-e5-base"),
        top_k=int(rag.get("top_k", 6)),
        chunk_size=int(rag.get("chunk_size", 800)),
        chunk_overlap=int(rag.get("chunk_overlap", 150)),
        search_mode=str(rag.get("search_mode", "hybrid_rerank")),
        bm25_weight=float(rag.get("bm25_weight", 0.5)),
        rerank_candidates=int(rag.get("rerank_candidates", 6)),
        reranker_model=str(rag.get("reranker_model", "BAAI/bge-reranker-v2-m3")),
        rerank_min_score=float(rag.get("rerank_min_score", 0.1)),
        rerank_max_length=int(rag.get("rerank_max_length", 512)),
        bedrock_read_timeout=int(bedrock.get("read_timeout", 300)),
        bedrock_connect_timeout=int(bedrock.get("connect_timeout", 10)),
        bedrock_max_attempts=int(bedrock.get("max_attempts", 3)),
        model_call_limit=int(agent.get("model_call_limit", 10)),
        tool_call_limit=int(agent.get("tool_call_limit", 8)),
        output_guard_retries=int(agent.get("output_guard_retries", 1)),
        citation_check=bool(guard.get("citation_check", True)),
        citation_max_claims=int(guard.get("citation_max_claims", 20)),
        citation_excerpt_chars=int(guard.get("citation_excerpt_chars", 1500)),
        allowed_domains=tuple(web.get("allowed_domains", [])),
        extra_sensitive_patterns=tuple(code.get("extra_sensitive_patterns", [])),
    )
