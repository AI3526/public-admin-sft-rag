"""하이브리드 검색기: 여러 검색기의 순위를 RRF(Reciprocal Rank Fusion)로 합친다. 점수 척도가 다른 검색기(BM25와 벡터)도 순위만 쓰므로 그대로 합칠 수 있다.
구성 검색기는 설정의 `retrievers` 목록으로 고른다(예: bm25 + 나중에 추가할 dense). 외부 패키지가 필요 없다."""
from __future__ import annotations
from collections import defaultdict
from ..schema import Chunk, Hit
from .base import Retriever


class HybridRetriever(Retriever):
    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, candidates: int = 50, weights: list[float] | None = None):
        self.parts = retrievers
        self.rrf_k, self.candidates = rrf_k, candidates
        self.weights = weights or [1.0] * len(retrievers)
        if len(self.weights) != len(self.parts):
            raise ValueError("weights 개수가 retrievers 개수와 달라요.")
        self.chunks: dict[str, Chunk] = {}

    def build(self, chunks: list[Chunk]) -> None:
        for r in self.parts:
            r.build(chunks)
        self.chunks = {c.chunk_id: c for c in chunks}

    def retrieve(self, query: str, k: int) -> list[Hit]:
        score: dict[str, float] = defaultdict(float)
        for w, r in zip(self.weights, self.parts):
            for h in r.retrieve(query, self.candidates):
                score[h.chunk_id] += w / (self.rrf_k + h.rank)
        top = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [Hit(cid, self.chunks[cid].doc_id, round(s, 6), rank) for rank, (cid, s) in enumerate(top, 1)]

    def describe(self) -> dict:
        return {"type": "hybrid", "rrf_k": self.rrf_k, "candidates": self.candidates, "weights": self.weights, "retrievers": [r.describe() for r in self.parts]}
