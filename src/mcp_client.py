"""MCP 클라이언트: 실습코드 탐색 MCP 서버(stdio)에 연결해 LangChain 도구로 변환한다.

- 서버는 현재 파이썬(`sys.executable`, 즉 venv)과 절대경로로 띄운다.
  (시스템 파이썬이 잡히거나 작업 폴더가 달라도 동작하도록)
- 서버 프로세스에는 CODE_ROOT만 넘긴다. 비밀값은 전달하지 않는다.
- 도구 목록은 시작할 때 한 번 받아 앱 종료까지 재사용한다.

사용법:
    python -m src.mcp_client   # 연결 확인: 도구 목록과 실습 폴더 최상위 트리 출력
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from langchain_core.tools import BaseTool

from src.config import PROJECT_ROOT, Settings, load_settings

SERVER_NAME = "code"
SERVER_SCRIPT = PROJECT_ROOT / "mcp_servers" / "code_server.py"


def build_connections(code_root: Path) -> dict:
    """MultiServerMCPClient에 넘길 연결 설정."""
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(SERVER_SCRIPT)],
            # mcp가 PATH 등 기본 환경변수와 합쳐 준다. 여기엔 CODE_ROOT만 넣는다.
            "env": {"CODE_ROOT": str(code_root)},
            "cwd": str(PROJECT_ROOT),
        }
    }


class CodeTools:
    """MCP 서버 연결과 LangChain 도구 목록을 들고 있는 객체.

    연결에 실패해도 예외를 던지지 않고 `connected=False`, `error`에 원인을 남긴다
    (시작 화면에 표시하고 앱은 강의자료 검색만으로 계속 동작).
    """

    def __init__(self, code_root: Path | None):
        self.code_root = code_root
        self.client = None
        self.tools: list[BaseTool] = []
        self.error: str | None = None

    @property
    def connected(self) -> bool:
        return bool(self.tools)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    async def connect(self) -> "CodeTools":
        from langchain_mcp_adapters.client import MultiServerMCPClient

        if self.code_root is None or not self.code_root.is_dir():
            self.error = "CODE_ROOT가 설정되지 않았거나 폴더가 없습니다 (.env 확인)"
            return self
        try:
            self.client = MultiServerMCPClient(build_connections(self.code_root))
            self.tools = await self.client.get_tools()
        except Exception as e:  # noqa: BLE001 - 연결 실패는 앱을 멈추지 않는다
            self.error = f"MCP 서버 연결 실패: {type(e).__name__}: {e}"
            self.tools = []
        return self

    async def __aenter__(self) -> "CodeTools":
        return await self.connect()

    async def __aexit__(self, *exc) -> None:
        # get_tools()는 도구 호출마다 세션을 열고 닫으므로 따로 정리할 연결이 없다
        self.client = None


async def load_code_tools(settings: Settings | None = None) -> CodeTools:
    settings = settings or load_settings()
    return await CodeTools(settings.code_root).connect()


def tool_text(result) -> str:
    """MCP 도구 결과(content 블록 목록 또는 문자열)를 텍스트로 합친다."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    return str(result)


async def _main() -> int:
    code = await load_code_tools()
    if not code.connected:
        print(f"연결 안 됨: {code.error}")
        return 1
    print(f"MCP 연결 성공 · 도구 {len(code.tools)}개")
    for t in code.tools:
        first_line = (t.description or "").strip().splitlines()[0]
        print(f"  - {t.name}: {first_line}")
    tree = next(t for t in code.tools if t.name == "list_code_tree")
    print("\nlist_code_tree(depth=1):")
    print(tool_text(await tree.ainvoke({"depth": 1})))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
