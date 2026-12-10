"""모델 답변의 `[답변]: … [출처]: …` 형식을 읽어 화면·API가 쓰는 상태와 출처 목록으로 바꾼다.
상태는 project3 가이드의 answered / abstained 와 같은 이름(되묻기는 이 과제에서 쓰지 않음)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

_ANS = re.compile(r"\[답변\]\s*:?\s*(.*?)(?=\n\s*\[출처\]|\Z)", re.S)
_SRC = re.compile(r"\[출처\]\s*:?\s*(.*)", re.S)
_ONE = re.compile(r"(?P<file>.+?)\s*\(?(?P<page>\d+)\)?\s*쪽")
ABSTAIN_PHRASE = "확인할 수 없"


@dataclass
class ParsedAnswer:
    text: str                                            # 모델이 쓴 전체 답변(원문)
    answer: str                                          # [답변] 부분
    sources: list[dict] = field(default_factory=list)    # [{"file": ..., "page": int}]
    status: str = "answered"                             # answered | abstained
    format_ok: bool = True                               # [답변]과 [출처]를 모두 찾았는가
    source_raw: str = ""


def parse_answer(text: str) -> ParsedAnswer:
    t = text.strip()
    m, s = _ANS.search(t), _SRC.search(t)
    answer = m.group(1).strip() if m else t
    source_raw = s.group(1).strip() if s else ""
    sources = []
    if source_raw and source_raw != "없음":
        for piece in re.split(r"[\n;,]", source_raw):
            piece = piece.strip()
            mm = _ONE.search(piece)
            if mm:
                sources.append({"file": mm.group("file").strip().strip("()").strip(), "page": int(mm.group("page"))})
    abstained = (source_raw == "없음") or (ABSTAIN_PHRASE in answer and not sources)
    return ParsedAnswer(text=t, answer=answer, sources=sources, status="abstained" if abstained else "answered",
                        format_ok=bool(m and s), source_raw=source_raw)
