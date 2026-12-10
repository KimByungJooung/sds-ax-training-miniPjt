"""MCP 클라이언트 통합 테스트: 실제 stdio 서버 프로세스를 띄워 LangChain 도구로 받아 온다."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.mcp_client import SERVER_SCRIPT, CodeTools, build_connections, tool_text

FIXTURE = Path(__file__).parent / "fixtures" / "sample_project"


def test_build_connections_uses_current_python_and_absolute_path():
    import sys

    conn = build_connections(FIXTURE)["code"]
    assert conn["transport"] == "stdio"
    assert conn["command"] == sys.executable
    assert Path(conn["args"][0]).is_absolute() and Path(conn["args"][0]) == SERVER_SCRIPT
    # 서버에는 CODE_ROOT만 넘긴다
    assert conn["env"] == {"CODE_ROOT": str(FIXTURE)}


@pytest.fixture
async def code_tools():
    async with CodeTools(FIXTURE) as code:
        yield code


async def test_tools_loaded(code_tools):
    assert code_tools.connected, code_tools.error
    assert sorted(code_tools.names) == ["grep_code", "list_code_tree", "read_code_file"]


def _tool(code: CodeTools, name: str):
    return next(t for t in code.tools if t.name == name)


async def test_read_code_file_over_stdio(code_tools):
    out = tool_text(await _tool(code_tools, "read_code_file").ainvoke({"path": "train.py"}))
    assert "train.py (L1-" in out
    assert "| def train" in out


async def test_sandbox_over_stdio(code_tools):
    out = tool_text(await _tool(code_tools, "read_code_file").ainvoke({"path": "../x.py"}))
    assert "CODE_ROOT 밖" in out


async def test_grep_and_tree_over_stdio(code_tools):
    grep = tool_text(await _tool(code_tools, "grep_code").ainvoke({"pattern": "load_data", "glob": "*.py"}))
    assert "utils/helpers.py:1:" in grep
    tree = tool_text(await _tool(code_tools, "list_code_tree").ainvoke({"depth": 1}))
    assert "lab2.ipynb" in tree


async def test_no_code_root():
    code = await CodeTools(None).connect()
    assert not code.connected
    assert "CODE_ROOT" in code.error


async def test_missing_code_root_dir(tmp_path):
    code = await CodeTools(tmp_path / "nope").connect()
    assert not code.connected
