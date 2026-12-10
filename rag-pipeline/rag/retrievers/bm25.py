"""BM25 키워드 검색(외부 패키지 없이 직접 구현). 토크나이저와 매개변수는 설정으로 바꾼다."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from ..schema import Chunk, Hit
from ..text import get_tokenizer
from .base import Retriever


class BM25Retriever(Retriever):
    def __init__(self, tokenizer: str = "char_ngram", ngram=(2, 3), k1: float = 1.5, b: float = 0.75, index_title: bool = True):
        self.tok_name, self.ngram, self.k1, self.b, self.index_title = tokenizer, tuple(ngram), k1, b, index_title
        self.tok = get_tokenizer(tokenizer, self.ngram)
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lens: list[int] = []
        for i, c in enumerate(chunks):
            toks = self.tok(f"{c.title}\n{c.text}" if self.index_title else c.text)
            self.lens.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.n = len(chunks)
        self.avg = sum(self.lens) / max(1, self.n)

    def retrieve(self, query: str, k: int) -> list[Hit]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(self.tok(query)):
            post = self.postings.get(term)
            if not post:
                continue
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for i, tf in post:
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [Hit(self.chunks[i].chunk_id, self.chunks[i].doc_id, round(s, 6), r) for r, (i, s) in enumerate(top, 1)]

    def describe(self) -> dict:
        return {"type": "bm25", "tokenizer": self.tok_name, "ngram": list(self.ngram), "k1": self.k1, "b": self.b, "index_title": self.index_title}
