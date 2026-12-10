"""인쇄 쪽 번호 찾기. 모델과 서비스는 PDF 뷰어 기준 쪽수(표지 포함)를 쓰는데, 문서 하단에 인쇄된 쪽 번호와 다를 수 있다.
여기서는 쪽 본문에 실제로 적힌 표기(`- 3 -`)를 읽어 "PDF 4쪽(문서 표기 3쪽)"처럼 함께 보여 줄 수 있게 한다.
- exact: 그 쪽 본문 앞머리 또는 끝에 `- N -` 표기가 있음(정확)
- inferred: 표기가 있는 쪽들이 한 문서 안에서 같은 차이(PDF쪽 − 인쇄쪽)를 일관되게 보일 때, 표기가 없는 쪽에 그 차이를 적용(추정)
- 그 밖에는 알 수 없음(None). 표기가 없는 문서(큰 보고서 등)는 PDF 쪽수만 안내한다."""
from __future__ import annotations
import re
from collections import Counter, defaultdict
from .schema import Document

_LEAD = re.compile(r"^\s*[-–]\s*(\d{1,3})\s*[-–]")
_TAIL = re.compile(r"[-–]\s*(\d{1,3})\s*[-–]\s*$")


def printed_marker(text: str) -> int | None:
    t = (text or "").strip()
    m = _LEAD.match(t) or _TAIL.search(t)
    return int(m.group(1)) if m else None


class PrintedPageIndex:
    def __init__(self, docs: list[Document], min_marked: int = 3, min_share: float = 0.8):
        marked: dict[str, dict[int, int]] = defaultdict(dict)
        pages: dict[str, set[int]] = defaultdict(set)
        for d in docs:
            if d.page is None:
                continue
            pages[d.source].add(d.page)
            n = printed_marker(d.text)
            if n is not None:
                marked[d.source][d.page] = n
        self.exact: dict[tuple[str, int], int] = {}
        self.offset: dict[str, int] = {}
        for src, mp in marked.items():
            for pg, n in mp.items():
                self.exact[(src, pg)] = n
            offs = Counter(pg - n for pg, n in mp.items())
            off, cnt = offs.most_common(1)[0]
            if len(mp) >= min_marked and cnt / len(mp) >= min_share:
                self.offset[src] = off

    def label(self, source: str, page: int) -> dict | None:
        """{"printed_page": 3, "kind": "exact"|"inferred"} 또는 None."""
        if (source, page) in self.exact:
            return {"printed_page": self.exact[(source, page)], "kind": "exact"}
        if source in self.offset and page - self.offset[source] >= 1:
            return {"printed_page": page - self.offset[source], "kind": "inferred"}
        return None
