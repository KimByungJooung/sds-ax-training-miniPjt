"""실습코드 탐색 MCP 서버: 도구 함수 단위 테스트.

민감 파일은 저장소에 두지 않고 tmp_path에 가짜 값으로 만든다.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from mcp_servers import code_server as cs
from mcp_servers.code_server import (
    SENSITIVE_MARK,
    SENSITIVE_REFUSAL,
    CodeRoot,
    grep_code_impl,
    is_sensitive,
    list_code_tree_impl,
    read_code_file_impl,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_project"
FAKE_VALUE = "FAKE_VALUE_FOR_TEST_ONLY"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root)
    # 민감 파일 (가짜 값)
    (root / ".env").write_text(f"API_KEY={FAKE_VALUE}\n", encoding="utf-8")
    (root / ".env.example").write_text(f"API_KEY={FAKE_VALUE}\n", encoding="utf-8")
    (root / "config").mkdir()
    (root / "config" / "secret_settings.yaml").write_text(f"token: {FAKE_VALUE}\n", encoding="utf-8")
    (root / "keys").mkdir()
    (root / "keys" / "server.pem").write_text(f"{FAKE_VALUE}\n", encoding="utf-8")
    (root / ".aws").mkdir()
    (root / ".aws" / "config").write_text(f"region={FAKE_VALUE}\n", encoding="utf-8")
    # 제외 대상
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_text("const def_train = 1;\n", encoding="utf-8")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "train.cpython-311.pyc").write_bytes(b"\x00\x01def train")
    (root / "model.bin").write_bytes(b"def train\x00\x00\x00")
    (root / "big.txt").write_text("def train\n" * 120_000, encoding="utf-8")  # 1MB 초과
    # 프로젝트 밖 파일
    (tmp_path / "outside.txt").write_text("OUTSIDE\n", encoding="utf-8")
    return root


@pytest.fixture
def cfg(project: Path) -> CodeRoot:
    return CodeRoot(project)


# -- 샌드박스 -----------------------------------------------------------------


@pytest.mark.parametrize("path", ["../outside.txt", "utils/../../outside.txt"])
def test_relative_escape_blocked(cfg, path):
    assert "CODE_ROOT 밖" in read_code_file_impl(cfg, path)
    assert "CODE_ROOT 밖" in list_code_tree_impl(cfg, "..")
    assert "CODE_ROOT 밖" in grep_code_impl(cfg, "OUTSIDE", "..")


def test_absolute_path_blocked(cfg, project):
    outside = str((project.parent / "outside.txt").resolve())
    assert "CODE_ROOT 밖" in read_code_file_impl(cfg, outside)


def test_absolute_path_inside_root_allowed(cfg, project):
    assert "def train" in read_code_file_impl(cfg, str(project / "train.py"))


def test_symlink_outside_blocked(cfg, project):
    link = project / "link_out.txt"
    try:
        os.symlink(project.parent / "outside.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("심볼릭 링크를 만들 권한이 없음 (Windows 개발자 모드 필요)")
    assert "CODE_ROOT 밖" in read_code_file_impl(cfg, "link_out.txt")
    assert "일치하는 내용이 없습니다" in grep_code_impl(cfg, "OUTSIDE")

# -- 민감 파일 ----------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [".env", ".env.example", "config/secret_settings.yaml", "keys/server.pem", ".aws/config"],
)
def test_sensitive_read_refused(cfg, path):
    out = read_code_file_impl(cfg, path)
    assert out == SENSITIVE_REFUSAL
    assert FAKE_VALUE not in out


def test_sensitive_excluded_from_grep(cfg):
    out = grep_code_impl(cfg, "FAKE_VALUE")
    assert FAKE_VALUE not in out
    assert "일치하는 내용이 없습니다" in out
    assert grep_code_impl(cfg, "API_KEY", ".env") == SENSITIVE_REFUSAL


def test_sensitive_marked_in_tree(cfg):
    tree = list_code_tree_impl(cfg)
    assert f".env {SENSITIVE_MARK}" in tree
    assert f"server.pem {SENSITIVE_MARK}" in tree
    assert f"secret_settings.yaml {SENSITIVE_MARK}" in tree
    assert f"train.py {SENSITIVE_MARK}" not in tree
    assert FAKE_VALUE not in tree


@pytest.mark.parametrize(
    "name",
    [".env", ".ENV", ".env.local", "id_rsa", "id_ed25519.pub", "credentials.json",
     "my_secret.txt", "a.key", "b.p12", "c.pfx", ".netrc", ".npmrc", ".pypirc", ".ssh/known_hosts"],
)
def test_is_sensitive_defaults(name):
    assert is_sensitive(name)


def test_is_sensitive_normal_files():
    for name in ["train.py", "env.py", "lab2.ipynb", "keyboard.py"]:
        assert not is_sensitive(name)


def test_extra_patterns_add_only(project):
    (project / "tokens.yaml").write_text("x: 1\n", encoding="utf-8")
    cfg = CodeRoot(project, extra_patterns=("tokens.*",))
    assert read_code_file_impl(cfg, "tokens.yaml") == SENSITIVE_REFUSAL
    # 추가 패턴이 있어도 기본 패턴은 그대로
    assert read_code_file_impl(cfg, ".env") == SENSITIVE_REFUSAL


# -- 제외 대상 ----------------------------------------------------------------


def test_excluded_dirs_hidden_from_tree(cfg):
    tree = list_code_tree_impl(cfg)
    assert "node_modules" not in tree
    assert "__pycache__" not in tree
    assert "utils/" in tree


def test_grep_skips_excluded_binary_large(cfg):
    out = grep_code_impl(cfg, "def train")
    assert "train.py:6:" in out
    for skipped in ["node_modules", "__pycache__", "model.bin", "big.txt"]:
        assert skipped not in out


def test_read_binary_and_large_refused(cfg):
    assert "바이너리" in read_code_file_impl(cfg, "model.bin")
    assert "1MB" in read_code_file_impl(cfg, "big.txt")
    assert "제외 폴더" in read_code_file_impl(cfg, "node_modules/x.js")


# -- grep ---------------------------------------------------------------------


def test_grep_glob_and_path(cfg):
    out = grep_code_impl(cfg, "load_data", glob="*.py")
    assert "train.py" in out and "utils/helpers.py:1:" in out
    out = grep_code_impl(cfg, "load_data", path="utils")
    assert "train.py" not in out


def test_grep_limit_50(cfg, project):
    (project / "many.py").write_text("hit = 1\n" * 80, encoding="utf-8")
    out = grep_code_impl(cfg, "hit", path="many.py").splitlines()
    assert len([l for l in out if l.startswith("many.py:")]) == 50
    out = grep_code_impl(cfg, "hit").splitlines()
    assert len([l for l in out if l.startswith("many.py:")]) == 50
    assert "50건에서 잘림" in out[-1]


def test_grep_invalid_regex(cfg):
    assert "잘못된 정규식" in grep_code_impl(cfg, "([")


# -- read ---------------------------------------------------------------------


def test_read_line_numbers_and_range(cfg):
    out = read_code_file_impl(cfg, "train.py", 6, 7)
    assert out.splitlines()[0].startswith("train.py (L6-7 / 전체")
    assert "6| def train" in out
    assert "data = load_data()" in out
    assert "loss = 1.0" not in out


def test_read_limit_400(cfg, project):
    (project / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 1001)), encoding="utf-8")
    out = read_code_file_impl(cfg, "long.py")
    assert "L1-400" in out
    assert "x400 = 400" in out and "x401 = 401" not in out
    assert "start_line=401" in out
    out = read_code_file_impl(cfg, "long.py", 500, 2000)
    assert "L500-899" in out


def test_read_missing_file(cfg):
    assert "파일이 없습니다" in read_code_file_impl(cfg, "nope.py")


# -- 노트북 -------------------------------------------------------------------


def test_notebook_cells(cfg):
    out = read_code_file_impl(cfg, "lab2.ipynb")
    assert "[cell 1] (markdown)" in out
    assert "[cell 2] (code)" in out
    assert "[cell 3] (code)" in out
    assert "from langchain_chroma import Chroma" in out
    assert "OUTPUT_SHOULD_BE_HIDDEN" not in out


def test_notebook_grep_uses_converted_lines(cfg):
    out = grep_code_impl(cfg, "as_retriever")
    line = next(l for l in out.splitlines() if l.startswith("lab2.ipynb:"))
    no = int(line.split(":")[1])
    assert "as_retriever" in read_code_file_impl(cfg, "lab2.ipynb", no, no)
    assert "OUTPUT_SHOULD_BE_HIDDEN" not in grep_code_impl(cfg, "OUTPUT_SHOULD")


# -- MCP 등록 / CODE_ROOT 없음 ------------------------------------------------


async def test_mcp_tools_registered():
    tools = {t.name for t in await cs.mcp.list_tools()}
    assert tools == {"list_code_tree", "grep_code", "read_code_file"}


def test_tool_without_code_root(monkeypatch):
    monkeypatch.setattr(cs, "_cfg", None)
    monkeypatch.setattr(cs, "load_code_root", lambda: None)
    assert "CODE_ROOT" in cs.read_code_file("train.py")
