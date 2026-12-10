"""글자 정리와 토크나이저. 검색기가 질문과 문서를 같은 방식으로 쪼개 비교할 수 있게 한다."""
from __future__ import annotations
import re
import unicodedata
from typing import Callable

_WORD = re.compile(r"[0-9A-Za-z가-힣]+")


def norm(s: str) -> str:
    """같은 문서인지 비교하는 용도: 유니코드 정리 후 공백 제거."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def get_tokenizer(name: str, ngram: tuple[int, int] = (2, 3)) -> Callable[[str], list[str]]:
    def words(s: str) -> list[str]:
        return _WORD.findall(unicodedata.normalize("NFKC", s).lower())

    if name in ("word", "whitespace"):
        return words
    if name == "char_ngram":
        lo, hi = ngram

        def grams(s: str) -> list[str]:
            out: list[str] = []
            for w in words(s):
                if len(w) < lo:
                    out.append(w)
                    continue
                for n in range(lo, hi + 1):
                    out.extend(w[i:i + n] for i in range(len(w) - n + 1))
            return out
        return grams
    raise ValueError(f"알 수 없는 토크나이저: {name}")
