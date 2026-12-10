"""검색된 조각을 모델 입력용 지문으로 만든다(문맥 만들기). 입력 토큰 한도 안에서 순위가 높은 쪽부터 채운다.
- 지문 머리글은 학습 때와 같은 `[문서N] 파일명 (N쪽)`(D43).
- 토큰 세기는 TokenCounter로 갈아 끼운다: ApproxCounter(가볍고 보수적) 또는 HFTokenizerCounter(정확, tokenizers 필요)."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from .schema import Chunk, Hit

NL = chr(10)


class TokenCounter(ABC):
    @abstractmethod
    def count(self, text: str) -> int: ...

    def describe(self) -> dict:
        return {"type": type(self).__name__}


class ApproxCounter(TokenCounter):
    """글자 수로 어림. 기본값 0.95는 KoRAG 쪽 300개 표본에서 잰 토큰/글자 비율의 최댓값(평균 0.77, p95 0.90)이라 한도를 넘기지 않는 쪽으로 어긋난다."""
    def __init__(self, tokens_per_char: float = 0.95):
        self.r = tokens_per_char

    def count(self, text: str) -> int:
        return int(len(text) * self.r) + 1

    def describe(self) -> dict:
        return {"type": "approx", "tokens_per_char": self.r}


class HFTokenizerCounter(TokenCounter):
    def __init__(self, repo: str = "unsloth/Qwen3-14B-unsloth-bnb-4bit", revision: str = "46105e245750aad3be7fd1d81c21cb03a0e438ed"):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.repo, self.revision = repo, revision
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))

    def count(self, text: str) -> int:
        return len(self.tok.encode(text).ids)

    def describe(self) -> dict:
        return {"type": "hf_tokenizer", "repo": self.repo, "revision": self.revision}


def build_counter(cfg: dict | None) -> TokenCounter:
    cfg = dict(cfg or {"type": "approx"})
    kind = cfg.pop("type")
    if kind == "approx":
        return ApproxCounter(**cfg)
    if kind == "hf_tokenizer":
        return HFTokenizerCounter(**cfg)
    raise ValueError(f"알 수 없는 토큰 세기 방식: {kind}")


@dataclass
class BuiltContext:
    text: str
    chunks: list[Chunk] = field(default_factory=list)   # 실제로 입력에 들어간 조각(순서대로)
    truncated: bool = False                              # 한도 때문에 첫 조각 본문을 잘랐는가
    dropped: list[str] = field(default_factory=list)     # 한도나 쪽 수 제한 때문에 못 넣은 조각 ID


class ContextBuilder:
    """검색된 조각 → 모델 입력 지문. `expand`로 무엇을 보낼지 고른다.
    - none: 찾은 조각 그대로(쪽 통째로 색인했다면 쪽 전체와 같다)
    - page: 찾은 조각이 속한 **쪽 전체**(parent-child). 작은 조각으로 찾고 학습 때와 같은 모양(쪽 통째)으로 보낸다
    - neighbors: 찾은 조각과 앞뒤 `neighbors`개 조각(같은 쪽 안, 이어 붙임). 쪽 전체보다 짧다
    같은 쪽에서 여러 조각이 찾혀도 page·neighbors는 쪽당 한 번만 넣는다(`max_pages`는 쪽 수 제한)."""
    def __init__(self, counter: TokenCounter, max_input_tokens: int = 1664, max_pages: int = 2, reserve_tokens: int = 0,
                 expand: str = "none", neighbors: int = 1):
        """max_input_tokens: 시스템 프롬프트와 질문까지 포함한 입력 한도(KoRAG: 2048-출력 384=1664).
        reserve_tokens: 지문 말고 쓰는 토큰의 여유. 질문 토큰은 build()의 extra_tokens로 넘긴다."""
        if expand not in ("none", "page", "neighbors"):
            raise ValueError(f"알 수 없는 expand: {expand}")
        self.counter, self.max_input, self.max_pages, self.reserve = counter, max_input_tokens, max_pages, reserve_tokens
        self.expand, self.neighbors = expand, neighbors
        self.parents: dict[str, Chunk] = {}              # parent_id -> 쪽 전체(whole) 조각
        self.siblings: dict[str, list[Chunk]] = {}       # parent_id -> 그 쪽의 조각들(순서대로)

    def index(self, chunks: list[Chunk], parents: list[Chunk] | None = None) -> "ContextBuilder":
        """expand가 page·neighbors일 때 필요한 색인을 만든다. parents는 같은 문서를 whole로 조각낸 목록(쪽 전체 본문)."""
        self.siblings = {}
        for c in sorted(chunks, key=lambda x: (x.parent_id or x.doc_id, x.chunk_index)):
            self.siblings.setdefault(c.parent_id or c.doc_id, []).append(c)
        self.parents = {c.parent_id or c.doc_id: c for c in (parents or [])}
        return self

    @staticmethod
    def header(i: int, c: Chunk) -> str:
        page = f" ({c.page}쪽)" if c.page else ""
        return f"[문서{i}] {c.source or c.title}{page}"

    def _units(self, hits: list[Hit], chunk_by_id: dict[str, Chunk]) -> list[Chunk]:
        """순위 순서대로 모델에 보낼 단위를 만든다(page·neighbors는 같은 쪽을 한 번만)."""
        units, seen = [], set()
        for h in hits:
            c = chunk_by_id[h.chunk_id]
            pid = c.parent_id or c.doc_id
            if self.expand == "none":
                units.append(c)
                continue
            if pid in seen:
                continue
            seen.add(pid)
            if self.expand == "page":
                units.append(self.parents.get(pid, c))
            else:
                sib = self.siblings.get(pid, [c])
                lo, hi = max(0, c.chunk_index - self.neighbors), min(len(sib) - 1, c.chunk_index + self.neighbors)
                part = sib[lo:hi + 1]
                units.append(Chunk(chunk_id="+".join(x.chunk_id for x in part), doc_id=c.doc_id, title=c.title, text=NL.join(x.text for x in part),
                                   source=c.source, page=c.page, chunk_index=part[0].chunk_index, n_chunks=c.n_chunks, parent_id=pid))
        return units

    def build(self, hits: list[Hit], chunk_by_id: dict[str, Chunk], extra_tokens: int = 0) -> BuiltContext:
        budget = self.max_input - self.reserve - extra_tokens
        parts, used, truncated, dropped = [], [], False, []
        for c in self._units(hits, chunk_by_id):
            if len(used) >= self.max_pages:
                dropped.append(c.chunk_id)
                continue
            head = self.header(len(used) + 1, c)
            body = c.text.strip()
            cost = self.counter.count(head + NL + body) + 2
            if cost > budget:
                if used:                       # 이미 하나 넣었다면 다음 단위는 통째로 못 넣는다
                    dropped.append(c.chunk_id)
                    continue
                keep = max(0, int(len(body) * budget / max(cost, 1)) - 20)   # 첫 단위가 너무 길면 한도에 맞게 자른다
                body, truncated = body[:keep].rstrip(), True
                cost = self.counter.count(head + NL + body) + 2
            parts.append(head + NL + body)
            used.append(c)
            budget -= cost
        return BuiltContext(text=(NL + NL).join(parts), chunks=used, truncated=truncated, dropped=dropped)
