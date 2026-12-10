"""실습코드 탐색 MCP 서버 (FastMCP, stdio, 읽기 전용).

도구 3종:
    list_code_tree(path=".", depth=3)
    grep_code(pattern, path=".", glob=None)            # 최대 50건
    read_code_file(path, start_line=None, end_line=None)  # 최대 400줄

가드레일:
    - 샌드박스: 모든 경로는 CODE_ROOT 아래로 resolve되어야 한다 (.., 절대경로, 바깥 심볼릭 링크 차단).
    - 민감 파일(.env, 키, 인증서 등)은 내용을 절대 돌려주지 않는다.
    - 쓰기·실행 도구는 없다.

실행:
    python mcp_servers/code_server.py                                   # stdio 서버
    npx @modelcontextprotocol/inspector python mcp_servers/code_server.py  # Inspector로 확인
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# 서버를 단독 스크립트로 실행해도 src 패키지를 import할 수 있게 한다
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

MAX_GREP_RESULTS = 50
MAX_READ_LINES = 400
MAX_FILE_BYTES = 1_000_000  # 1MB 초과 파일은 제외
BINARY_SNIFF_BYTES = 8192
MAX_LINE_CHARS = 300  # grep 결과 한 줄 최대 길이

EXCLUDED_DIRS = frozenset(
    {".git", "venv", ".venv", "node_modules", "__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
)

# 코드에 고정된 기본 민감 파일 패턴. 설정(extra_sensitive_patterns)으로 추가만 할 수 있다.
DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "credentials*",
    "*secret*",
    ".netrc",
    ".npmrc",
    ".pypirc",
)
# 이 폴더 아래의 파일은 모두 민감 파일
SENSITIVE_DIRS = frozenset({".aws", ".ssh"})

SENSITIVE_REFUSAL = "권한·계정 정보 파일이라 열람할 수 없습니다"
SENSITIVE_MARK = "[민감 파일]"


class SandboxError(Exception):
    """CODE_ROOT 밖을 가리키는 경로."""


@dataclass(frozen=True)
class CodeRoot:
    """탐색 범위와 민감 파일 패턴."""

    root: Path
    extra_patterns: tuple[str, ...] = ()

    @property
    def patterns(self) -> tuple[str, ...]:
        return DEFAULT_SENSITIVE_PATTERNS + tuple(p.lower() for p in self.extra_patterns)


# ---------------------------------------------------------------------------
# 검사 함수
# ---------------------------------------------------------------------------


def resolve_in_root(root: Path, path: str) -> Path:
    """`root / path`를 resolve하고 root 밖이면 SandboxError를 던진다.

    resolve()가 `..`와 심볼릭 링크를 모두 풀어 주므로, 결과가 root 아래인지만 보면
    상대경로 탈출·절대경로·바깥을 가리키는 링크를 한 번에 막을 수 있다.
    """
    base = root.resolve()
    target = (base / (path or ".")).resolve()
    if not target.is_relative_to(base):
        raise SandboxError(f"CODE_ROOT 밖의 경로는 열 수 없습니다: {path}")
    return target


def rel(root: Path, target: Path) -> str:
    rp = target.relative_to(root.resolve()).as_posix()
    return rp or "."


def is_sensitive(rel_path: str, patterns: tuple[str, ...] = DEFAULT_SENSITIVE_PATTERNS) -> bool:
    parts = [p.lower() for p in Path(rel_path).parts]
    if not parts:
        return False
    if any(p in SENSITIVE_DIRS for p in parts[:-1]):
        return True
    name = parts[-1]
    return any(fnmatch.fnmatchcase(name, pat.lower()) for pat in patterns)


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIRS


def is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        return b"\x00" in f.read(BINARY_SNIFF_BYTES)


def too_large(path: Path) -> bool:
    return path.stat().st_size > MAX_FILE_BYTES


def _in_excluded_dir(root: Path, target: Path) -> bool:
    return any(is_excluded_dir(p) for p in target.relative_to(root.resolve()).parts)


# ---------------------------------------------------------------------------
# 파일 읽기
# ---------------------------------------------------------------------------


def notebook_to_text(raw: str) -> str:
    """.ipynb를 `[cell N] (code|markdown)` 헤더 + 소스로 바꾼다. 출력은 뺀다."""
    nb = json.loads(raw)
    blocks = []
    for i, cell in enumerate(nb.get("cells", []), start=1):
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        blocks.append(f"[cell {i}] ({cell.get('cell_type', 'code')})\n{source.rstrip()}")
    return "\n\n".join(blocks)


def read_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".ipynb":
        try:
            return notebook_to_text(raw)
        except (json.JSONDecodeError, AttributeError):
            return raw
    return raw


def iter_files(cfg: CodeRoot, start: Path, glob: str | None = None):
    """start 아래에서 검색 대상 파일을 순서대로 낸다 (제외 폴더·민감·바이너리·대용량 제외)."""
    base = cfg.root.resolve()
    for dirpath, dirnames, filenames in os.walk(start):
        dirnames[:] = sorted(d for d in dirnames if not is_excluded_dir(d))
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            try:
                real = fpath.resolve()
            except OSError:
                continue
            if not real.is_relative_to(base):  # 바깥을 가리키는 링크
                continue
            rp = fpath.relative_to(base).as_posix()
            if glob and not (fnmatch.fnmatch(fname, glob) or fnmatch.fnmatch(rp, glob)):
                continue
            if is_sensitive(rp, cfg.patterns):
                continue
            try:
                if too_large(real) or is_binary(real):
                    continue
            except OSError:
                continue
            yield rp, real


# ---------------------------------------------------------------------------
# 도구 로직 (테스트에서 직접 호출)
# ---------------------------------------------------------------------------


def list_code_tree_impl(cfg: CodeRoot, path: str = ".", depth: int = 3) -> str:
    try:
        target = resolve_in_root(cfg.root, path)
    except SandboxError as e:
        return f"오류: {e}"
    if not target.exists():
        return f"오류: 경로가 없습니다: {path}"
    if target.is_file():
        rp = rel(cfg.root, target)
        return f"{rp} {SENSITIVE_MARK}" if is_sensitive(rp, cfg.patterns) else rp

    depth = max(1, min(int(depth), 10))
    lines = [f"{rel(cfg.root, target)}/"]

    def walk(d: Path, level: int) -> None:
        try:
            entries = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for entry in entries:
            indent = "  " * level
            if entry.is_dir():
                if is_excluded_dir(entry.name):
                    continue
                try:
                    if not entry.resolve().is_relative_to(cfg.root.resolve()):
                        continue
                except OSError:
                    continue
                lines.append(f"{indent}{entry.name}/")
                if level < depth:
                    walk(entry, level + 1)
            else:
                rp = entry.relative_to(cfg.root.resolve()).as_posix()
                mark = f" {SENSITIVE_MARK}" if is_sensitive(rp, cfg.patterns) else ""
                lines.append(f"{indent}{entry.name}{mark}")

    walk(target, 1)
    return "\n".join(lines)


def grep_code_impl(cfg: CodeRoot, pattern: str, path: str = ".", glob: str | None = None) -> str:
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"오류: 잘못된 정규식입니다: {e}"
    try:
        target = resolve_in_root(cfg.root, path)
    except SandboxError as e:
        return f"오류: {e}"
    if not target.exists():
        return f"오류: 경로가 없습니다: {path}"

    if target.is_file():
        rp = rel(cfg.root, target)
        if is_sensitive(rp, cfg.patterns):
            return SENSITIVE_REFUSAL
        files = [] if (too_large(target) or is_binary(target)) else [(rp, target)]
    else:
        files = iter_files(cfg, target, glob)

    results: list[str] = []
    truncated = False
    for rp, fpath in files:
        for no, line in enumerate(read_text(fpath).splitlines(), start=1):
            if regex.search(line):
                if len(results) >= MAX_GREP_RESULTS:
                    truncated = True
                    break
                results.append(f"{rp}:{no}: {line.strip()[:MAX_LINE_CHARS]}")
        if truncated:
            break

    if not results:
        return f"'{pattern}'와 일치하는 내용이 없습니다."
    if truncated:
        results.append(f"(결과 {MAX_GREP_RESULTS}건에서 잘림. path나 glob으로 범위를 좁히세요)")
    return "\n".join(results)


def read_code_file_impl(
    cfg: CodeRoot, path: str, start_line: int | None = None, end_line: int | None = None
) -> str:
    try:
        target = resolve_in_root(cfg.root, path)
    except SandboxError as e:
        return f"오류: {e}"
    rp = rel(cfg.root, target)
    # 민감 파일 검사를 존재 여부보다 먼저 한다 (있는지 없는지도 흘리지 않음)
    if is_sensitive(rp, cfg.patterns):
        return SENSITIVE_REFUSAL
    if not target.is_file():
        return f"오류: 파일이 없습니다: {path}"
    if _in_excluded_dir(cfg.root, target):
        return f"오류: 탐색 제외 폴더의 파일입니다: {path}"
    if too_large(target):
        return f"오류: 1MB를 넘는 파일은 열 수 없습니다: {path}"
    if is_binary(target):
        return f"오류: 바이너리 파일은 열 수 없습니다: {path}"

    lines = read_text(target).splitlines()
    total = len(lines)
    start = max(1, int(start_line or 1))
    end = min(total, int(end_line) if end_line else total)
    end = min(end, start + MAX_READ_LINES - 1)
    if total == 0:
        return f"{rp} (빈 파일)"
    if start > total:
        return f"오류: 시작 줄 {start}이 파일 길이({total}줄)를 넘습니다"

    width = len(str(end))
    body = "\n".join(f"{no:>{width}}| {lines[no - 1]}" for no in range(start, end + 1))
    header = f"{rp} (L{start}-{end} / 전체 {total}줄)"
    footer = ""
    if end < total and (end_line is None or end < int(end_line)):
        footer = f"\n(최대 {MAX_READ_LINES}줄까지 표시. 이어서 보려면 start_line={end + 1})"
    return f"{header}\n{body}{footer}"


# ---------------------------------------------------------------------------
# MCP 서버
# ---------------------------------------------------------------------------


def load_code_root() -> CodeRoot | None:
    """CODE_ROOT(환경변수 또는 .env)와 추가 민감 패턴(config.toml)을 읽는다."""
    from src.config import load_settings

    settings = load_settings()
    if not settings.code_root_available:
        return None
    return CodeRoot(settings.code_root, settings.extra_sensitive_patterns)


_cfg: CodeRoot | None = None
NO_ROOT_MESSAGE = "오류: CODE_ROOT가 설정되지 않았거나 폴더가 없습니다. .env의 CODE_ROOT를 확인하세요."


def _get_cfg() -> CodeRoot | None:
    global _cfg
    if _cfg is None:
        _cfg = load_code_root()
    return _cfg


# INFO 로그(요청마다 출력)가 CLI 화면을 어지럽히지 않도록 WARNING 이상만 stderr로 낸다
mcp = FastMCP("code-explorer", log_level="WARNING")


@mcp.tool()
def list_code_tree(path: str = ".", depth: int = 3) -> str:
    """실습 프로젝트의 폴더·파일 구조를 트리로 보여 준다.

    코드 질문이면 가장 먼저 호출해 어떤 파일이 있는지 파악한다.

    Args:
        path: CODE_ROOT 기준 상대 경로 (기본 ".")
        depth: 보여 줄 폴더 깊이 (기본 3)
    """
    cfg = _get_cfg()
    return list_code_tree_impl(cfg, path, depth) if cfg else NO_ROOT_MESSAGE


@mcp.tool()
def grep_code(pattern: str, path: str = ".", glob: str | None = None) -> str:
    """실습 코드에서 정규식으로 검색해 `경로:줄번호: 내용`을 최대 50건 돌려준다.

    Args:
        pattern: 파이썬 정규식 (예: "def train", "ChatBedrock")
        path: 검색할 폴더 또는 파일 (CODE_ROOT 기준, 기본 ".")
        glob: 파일 이름 필터 (예: "*.py", "*.ipynb")
    """
    cfg = _get_cfg()
    return grep_code_impl(cfg, pattern, path, glob) if cfg else NO_ROOT_MESSAGE


@mcp.tool()
def read_code_file(path: str, start_line: int | None = None, end_line: int | None = None) -> str:
    """실습 코드 파일을 줄 번호와 함께 읽는다 (한 번에 최대 400줄).

    .ipynb는 `[cell N] (code|markdown)` 형식으로 셀 소스만 보여 준다.
    답변에서 인용할 때는 경로와 줄 번호(또는 셀 번호)를 출처로 쓴다.

    Args:
        path: CODE_ROOT 기준 파일 경로
        start_line: 시작 줄 (1부터, 선택)
        end_line: 끝 줄 (포함, 선택)
    """
    cfg = _get_cfg()
    return read_code_file_impl(cfg, path, start_line, end_line) if cfg else NO_ROOT_MESSAGE


if __name__ == "__main__":
    mcp.run()  # 기본 transport = stdio
