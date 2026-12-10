"""검색기 공장. 새 검색기(벡터 등)는 같은 모양(Retriever)으로 만든 뒤 아래 표에 이름만 추가한다.
하이브리드는 `{"type": "hybrid", "retrievers": [{...}, {...}]}`처럼 다른 검색기 설정을 안에 넣어 만든다."""
from .base import Retriever
from .bm25 import BM25Retriever
from .hybrid import HybridRetriever

from .dense import DenseRetriever

REGISTRY = {"bm25": BM25Retriever, "dense": DenseRetriever}


def build_retriever(cfg: dict) -> Retriever:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "hybrid":
        parts = [build_retriever(c) for c in cfg.pop("retrievers")]
        return HybridRetriever(parts, **cfg)
    if kind not in REGISTRY:
        raise ValueError(f"등록되지 않은 검색기: {kind} (등록됨: {sorted(REGISTRY) + ['hybrid']})")
    return REGISTRY[kind](**cfg)
