"""임베딩(벡터) 검색기: KURE-v1로 쪽 본문을 벡터로 바꾸고 질문과 코사인 유사도로 찾는다. 실험(korag_v3/scripts/common/102_dense_experiment.py)과 같은 방식이다.
- 쪽 임베딩은 캐시 파일(.npy + 쪽 ID 목록)이 현재 조각 목록과 같으면 읽어 쓰고, 다르면 새로 계산해 저장한다(GPU 권장, 약 3천 쪽).
- torch, sentence-transformers가 있어야 한다(없으면 import할 때가 아니라 처음 쓸 때 안내 메시지와 함께 실패한다)."""
from __future__ import annotations
import json
import os
from ..schema import Chunk, Hit
from .base import Retriever

MODELS = {"kure": ("nlpai-lab/KURE-v1", ""), "arctic": ("dragonkue/snowflake-arctic-embed-l-v2.0-ko", "query: ")}
_ST: dict = {}


class DenseRetriever(Retriever):
    def __init__(self, key: str = "kure", cache_dir: str = "../korag_v3/data/results/common", device: str = "auto"):
        if key not in MODELS:
            raise ValueError(f"알 수 없는 임베딩 모델: {key} (등록됨: {sorted(MODELS)})")
        self.key, self.cache_dir, self.device = key, cache_dir, device
        self.model_name, self.qprefix = MODELS[key]
        self.chunks: list[Chunk] = []

    def _model(self):
        if self.key not in _ST:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("임베딩 검색에는 torch와 sentence-transformers가 필요합니다. README의 실행 명령(--with 옵션)을 확인하세요.") from e
            dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
            m = SentenceTransformer(self.model_name, device=dev)
            m.max_seq_length = 1024
            if dev == "cuda":
                m.half()   # 실험과 같은 정밀도(순위가 실험과 같게 나오도록)
            _ST[self.key] = m
        return _ST[self.key]

    def build(self, chunks: list[Chunk]) -> None:
        import numpy as np
        self.chunks = chunks
        cache, ids_file = os.path.join(self.cache_dir, f"emb_{self.key}.npy"), os.path.join(self.cache_dir, f"emb_{self.key}.ids.json")
        cid = [c.chunk_id for c in chunks]
        if os.path.exists(cache) and os.path.exists(ids_file) and json.load(open(ids_file, encoding="utf-8")) == cid:
            self.M = np.load(cache)
            return
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # 길이순 배치(속도)
        v = self._model().encode([texts[i] for i in order], batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        M = np.zeros_like(v)
        M[order] = v
        self.M = M.astype(np.float32)
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(cache, self.M)
        json.dump(cid, open(ids_file, "w", encoding="utf-8"))

    def retrieve(self, query: str, k: int) -> list[Hit]:
        import numpy as np
        q = self._model().encode([self.qprefix + query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        s = self.M @ q
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i].chunk_id, self.chunks[i].doc_id, round(float(s[i]), 6), r) for r, i in enumerate(top, 1)]

    def describe(self) -> dict:
        return {"type": "dense", "model": self.model_name}
