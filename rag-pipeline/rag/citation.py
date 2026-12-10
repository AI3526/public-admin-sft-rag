"""코드로 출처를 정한다. 모델이 [출처] 줄에 쓴 파일명·쪽수는 틀리는 일이 있어(보고서 46장), 답변 내용이 실제로 들어 있는 입력 쪽을 코드가 찾아 출처로 쓴다.
방법: 답변에서 수치(예: 78.1, 2023)와 글자 4-gram을 뽑아 입력에 들어간 쪽 본문과 맞춰 보고 점수가 높은 쪽을 고른다.
모델이 쓴 출처는 쓰지 않는다. 한계(근사): 답변이 본문 표현을 많이 바꿔 쓰거나 수치 없이 개념만 말하면 맞는 쪽을 못 찾을 수 있다(그때 출처는 비고, 화면에는 입력에 들어간 쪽이 [후보]로만 나온다)."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .schema import Chunk

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _flat(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _numbers(s: str) -> list[str]:
    out = []
    for m in _NUM.findall(s):
        t = m.replace(",", "")
        if ("." in t or len(t) >= 3) and t not in out:   # 한 자리·두 자리 정수는 우연히 맞는 일이 많아 뺀다
            out.append(t)
    return out


def _grams(s: str, n: int = 4) -> set[str]:
    t = _flat(s)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


@dataclass
class Attribution:
    sources: list[dict]            # [{"file", "page", "score", "evidence"}] 점수 높은 순. 못 찾으면 빈 목록
    method: str                    # code(코드가 찾음) | none(못 찾음)


def _best_line(page_text: str, ans_grams: set[str], nums: list[str]) -> str:
    """답변과 가장 많이 겹치는 줄(근거 문장 후보)."""
    best, best_s = "", 0
    for line in page_text.split("\n"):
        if len(_flat(line)) < 6:
            continue
        flat = _flat(line).replace(",", "")
        s = len(_grams(line) & ans_grams) + 5 * sum(n in flat for n in nums)
        if s > best_s:
            best, best_s = line.strip(), s
    return best


def attribute(answer: str, used: list[Chunk], max_sources: int = 3, rel: float = 0.6) -> Attribution:
    ans_grams, nums = _grams(answer), _numbers(answer)
    scored = []
    for c in used:
        flat = _flat(c.text).replace(",", "")
        sc = 5.0 * sum(n in flat for n in nums) + (len(ans_grams & _grams(c.text)) if ans_grams else 0) * 1.0
        scored.append((sc, c))
    scored.sort(key=lambda x: -x[0])
    # 점수가 너무 낮으면(답변과 거의 안 겹치면) 코드가 찾았다고 하지 않는다.
    floor = max(8.0, 0.25 * len(ans_grams)) if not nums else 5.0
    picked = [(s, c) for s, c in scored if s >= floor and s >= rel * scored[0][0]][:max_sources] if scored and scored[0][0] >= floor else []
    srcs = [{"file": c.source, "page": c.page, "score": round(s, 1), "evidence": _best_line(c.text, ans_grams, nums)} for s, c in picked]
    return Attribution(srcs, "code" if srcs else "none")
