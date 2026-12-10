"""비밀값 마스킹: 답변(출력 가드)과 Langfuse 트레이스 전송 전에 같은 함수를 쓴다.

가리는 대상 (CLAUDE.md §5.7):
    - AWS 액세스 키 ID (AKIA/ASIA + 16자)
    - AWS 비밀 키 형태 (40자 base64 문자열)
    - 접두어 키: sk-, pk-lf-, sk-lf-, tvly-
    - PEM 개인 키 블록
    - password= / secret= / token= / api_key= 뒤의 값
"""

from __future__ import annotations

import re
from typing import Any

MASK = "***"

_PATTERNS: list[tuple[re.Pattern, str]] = [
    # PEM 개인 키 블록 전체
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
            re.DOTALL,
        ),
        MASK,
    ),
    # Langfuse 키 (sk- 보다 먼저)
    (re.compile(r"\b(?:pk|sk)-lf-[A-Za-z0-9-]{8,}"), MASK),
    # Tavily 키
    (re.compile(r"\btvly-[A-Za-z0-9_-]{8,}"), MASK),
    # OpenAI·Anthropic 등 sk- 접두어 키
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), MASK),
    # AWS 액세스 키 ID
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), MASK),
    # 키=값 형태 (값만 가림)
    (
        re.compile(
            r"(?i)\b((?:password|passwd|pwd|secret|secret_key|token|api_key|apikey|access_key)"
            r"\s*[=:]\s*)(['\"]?)[^\s'\"]{4,}\2"
        ),
        r"\1\2" + MASK + r"\2",
    ),
    # AWS 비밀 키 형태: 영문 대소문자·숫자·+/ 로 된 정확히 40자 (앞뒤가 같은 문자군이 아님)
    (re.compile(r"(?<![A-Za-z0-9/+])(?=[A-Za-z0-9/+]*[A-Z])(?=[A-Za-z0-9/+]*[0-9])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])"), MASK),
]


def redact_text(text: str) -> tuple[str, int]:
    """문자열의 비밀값을 가린다. (가린 문자열, 가린 개수)."""
    count = 0
    for pattern, repl in _PATTERNS:
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def redact(data: Any) -> Any:
    """문자열·dict·list·tuple을 재귀로 돌며 비밀값을 가린다. 그 밖의 값은 그대로 둔다."""
    if isinstance(data, str):
        return redact_text(data)[0]
    if isinstance(data, dict):
        return {k: redact(v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact(v) for v in data]
    if isinstance(data, tuple):
        return tuple(redact(v) for v in data)
    return data


def langfuse_mask(*, data: Any, **_: Any) -> Any:
    """Langfuse `mask=` 옵션에 넘기는 함수 (키워드 인자 data)."""
    return redact(data)
