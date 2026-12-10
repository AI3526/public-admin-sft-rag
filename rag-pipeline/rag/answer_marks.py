"""'정답 내용이 들어 있는 조각'을 자동으로 표시한다(엄격한 검색 지표 hit_ans@k용).
방법: 잠근 판정 기준(key facts)의 `numeric_must`에서 수치 토큰(예: 254.0, 173.6, 1,096.3)을 뽑아, 조각 본문에 그 수치가 **모두** 들어 있으면 정답 내용이 있는 조각으로 본다.
한계(근사): 수치가 없는 문항(고유명사·설명형)은 판정 불가(N/A)로 두고 지표에서 뺀다. 표현이 달라 글자가 안 맞으면 놓칠 수 있다. 정답은 평가 점수를 매기는 데만 쓰고 검색·색인에는 쓰지 않는다."""
from __future__ import annotations
import json
import re

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(s: str) -> str:
    """쉼표와 공백을 없애 '1,096.3'과 '1096.3', '3.0 %p'와 '3.0%p'가 같게 비교되게 한다."""
    return re.sub(r"[,\s]", "", s)


def numeric_tokens(strings: list[str]) -> list[str]:
    """판정에 쓸 수치 토큰. 한 자리 정수처럼 흔한 숫자는 우연히 맞는 일이 많아 뺀다(소수점이 있거나 3자리 이상인 것만)."""
    out: list[str] = []
    for s in strings:
        for m in _NUM.findall(s):
            t = norm(m)
            if ("." in t or len(t) >= 3) and t not in out:
                out.append(t)
    return out


class AnswerMarks:
    def __init__(self, tokens_by_qid: dict[str, list[str]]):
        self.tokens = tokens_by_qid

    @classmethod
    def from_keyfacts(cls, path: str, id_prefix: str = "korag:") -> "AnswerMarks":
        items = json.load(open(path, encoding="utf-8"))["items"]
        return cls({f"{id_prefix}{it['id']}": numeric_tokens(it.get("numeric_must") or []) for it in items})

    def evaluable(self, qid: str) -> bool:
        return bool(self.tokens.get(qid))

    def check(self, qid: str, text: str) -> bool | None:
        """조각 본문에 이 문항의 수치 토큰이 모두 있으면 True. 수치가 없는 문항이면 None(판정 불가)."""
        toks = self.tokens.get(qid)
        if not toks:
            return None
        t = norm(text)
        return all(tok in t for tok in toks)
