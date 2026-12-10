"""출처 모델과 표시 형식, 인용 번호 처리.

출처는 그래프 상태(체크포인터)에 저장되므로 dict로 직렬화해 다룬다.
    PdfSource(file, page)                 → "강의자료.pdf p.12"
    CodeSource(path, start, end | cell)   → "week3/train.py L10-25", "lab2.ipynb cell 4"
    WebSource(url, title)                 → "제목 (https://...)"

모든 출처는 본문 일부 `excerpt`를 함께 들고 있다(인용 정확성 검사용).
excerpt는 비교·표시에 쓰지 않으므로(compare=False) 같은 위치의 출처는 본문이 달라도 하나로 합쳐진다.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Union


@dataclass(frozen=True)
class PdfSource:
    file: str
    page: int
    kind: str = "pdf"
    excerpt: str = field(default="", compare=False, repr=False)

    def label(self) -> str:
        return f"{self.file} p.{self.page}"


@dataclass(frozen=True)
class CodeSource:
    path: str
    start: int | None = None
    end: int | None = None
    cell: int | None = None
    kind: str = "code"
    excerpt: str = field(default="", compare=False, repr=False)

    def label(self) -> str:
        if self.cell is not None:
            return f"{self.path} cell {self.cell}"
        if self.start is not None:
            if self.end is None or self.end == self.start:
                return f"{self.path} L{self.start}"
            return f"{self.path} L{self.start}-{self.end}"
        return self.path


@dataclass(frozen=True)
class WebSource:
    url: str
    title: str = ""
    kind: str = "web"
    excerpt: str = field(default="", compare=False, repr=False)

    def label(self) -> str:
        title = (self.title or "").strip()
        # 제목이 없거나 URL 자체인 결과(Tavily가 종종 이렇게 줌)는 URL만 보여 준다
        if not title or title.startswith(("http://", "https://")) or title.rstrip("/") == self.url.rstrip("/"):
            return self.url
        return f"{title} ({self.url})"


Source = Union[PdfSource, CodeSource, WebSource]
_KINDS = {"pdf": PdfSource, "code": CodeSource, "web": WebSource}


def to_dict(source: Source) -> dict:
    return asdict(source)


def from_dict(data: dict) -> Source:
    cls = _KINDS[data["kind"]]
    return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def label(data: dict | Source) -> str:
    return (from_dict(data) if isinstance(data, dict) else data).label()


# ---------------------------------------------------------------------------
# 인용 번호
# ---------------------------------------------------------------------------

# [1], [1, 2], [1,2,3]
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# 코드 블록·인라인 코드 안의 [0] 같은 인덱스는 인용이 아니다
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


def _split_code(text: str) -> list[tuple[bool, str]]:
    """[(코드 여부, 조각)] 목록."""
    parts, pos = [], 0
    for m in _CODE.finditer(text):
        parts.append((False, text[pos : m.start()]))
        parts.append((True, m.group(0)))
        pos = m.end()
    parts.append((False, text[pos:]))
    return parts


def find_citations(answer: str) -> list[int]:
    """답변에 등장한 인용 번호를 등장 순서대로 (중복 포함) 돌려준다. 코드 안은 제외."""
    nums: list[int] = []
    for is_code, chunk in _split_code(answer):
        if is_code:
            continue
        for m in _CITATION.finditer(chunk):
            nums.extend(int(n) for n in re.split(r"\s*,\s*", m.group(1)))
    return nums


def number_sources(answer: str, sources: list[dict]) -> tuple[str, list[dict]]:
    """수집된 출처(1부터 번호)를 중복 제거하고, 답변에 인용된 순서대로 번호를 다시 매긴다.

    - 같은 출처(같은 파일·페이지 등)는 하나로 합친다.
    - 인용되지 않은 출처는 목록에서 뺀다.
    - 범위 밖 번호는 그대로 둔다 (출력 가드가 먼저 걸러 낸다).

    Returns:
        (번호를 고친 답변, 최종 출처 목록 — 인덱스 0이 [1])
    """
    keys = [from_dict(s) for s in sources]
    final: list[Source] = []
    remap: dict[int, int] = {}

    def new_number(old: int) -> int | None:
        if old in remap:
            return remap[old]
        if not 1 <= old <= len(keys):
            return None
        src = keys[old - 1]
        if src not in final:
            final.append(src)
        remap[old] = final.index(src) + 1
        return remap[old]

    def replace(m: re.Match) -> str:
        out: list[int] = []
        for n in re.split(r"\s*,\s*", m.group(1)):
            new = new_number(int(n))
            value = new if new is not None else int(n)
            if value not in out:
                out.append(value)
        return "[" + ", ".join(str(v) for v in out) + "]"

    pieces = [
        chunk if is_code else _DUP_ADJACENT.sub(r"[\1]", _CITATION.sub(replace, chunk))
        for is_code, chunk in _split_code(answer)
    ]
    return "".join(pieces), [to_dict(s) for s in final]


# 중복 합치기로 같은 번호가 된 연속 인용: "[4][4]" → "[4]"
_DUP_ADJACENT = re.compile(r"\[(\d+)\](?:\s*\[\1\])+")


ICONS = {"pdf": "📄", "code": "💻", "web": "🌐"}


def format_source_list(sources: list[dict]) -> str:
    """답변 아래에 붙는 출처 목록. 본문의 [n]과 번호가 같고, 종류별 아이콘을 붙인다."""
    return "\n".join(
        f"[{i}] {ICONS.get(s.get('kind', ''), '•')} {label(s)}" for i, s in enumerate(sources, start=1)
    )
