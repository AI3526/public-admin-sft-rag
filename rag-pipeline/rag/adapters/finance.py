"""금융 기초(finance-legal-mrc, span_extraction_how) 어댑터.
창고: 학습 풀(train_pool_v2) + 개발 + 최종 문서의 제목·본문. 같은 본문은 한 건으로 합친다(doc_id = 정규화한 본문의 해시).
질문: 개발·최종 잠금 파일의 질문 글과 정답 문서 ID. 지문 해시(context_sha256_16)로 원본과 일치를 검증한다."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from ..schema import Document, Query
from ..text import norm
from .base import DatasetAdapter


def _doc_id(context: str) -> str:
    return "fin-" + hashlib.sha1(norm(context).encode("utf-8")).hexdigest()[:12]


class FinanceAdapter(DatasetAdapter):
    name = "finance"

    def __init__(self, project_root: str = "..", include: tuple[str, ...] = ("train_pool", "dev", "final")):
        self.root = Path(project_root)
        self.include = tuple(include)
        self._docs: list[Document] | None = None

    # ---- 원본 읽기 ----
    def _frames(self):
        import pandas as pd  # 어댑터에서만 필요(서비스 실행에는 필요 없음)
        return (pd.read_parquet(self.root / "finance/data/source/train.parquet"), pd.read_parquet(self.root / "finance/data/source/test.parquet"))

    def _locked(self, split: str):
        f = {"dev": "finance/data/locked/dev_locked.json", "final": "finance/data/locked/final_eval_locked.json"}[split]
        tr, te = self._frames()
        out = []
        for x in json.load(open(self.root / f, encoding="utf-8"))["items"]:
            sp, n = x["row_id"].split(":")
            r = (tr if sp == "train" else te).iloc[int(n)]
            sha = hashlib.sha256(r.context.encode("utf-8")).hexdigest()[:16]
            assert sha == x["context_sha256_16"] and r.question == x["question"], f"원본과 불일치: {x['row_id']}"
            out.append((x["row_id"], r))
        return out

    # ---- 공통 모양으로 ----
    def documents(self) -> list[Document]:
        if self._docs is not None:
            return self._docs
        import pandas as pd
        seen: dict[str, Document] = {}

        def add(title: str, context: str, origin: str):
            did = _doc_id(context)
            if did in seen:
                seen[did].metadata["origins"].add(origin)
            else:
                t = " ".join(title.split())
                seen[did] = Document(doc_id=did, title=t, text=context.strip(), source=t, metadata={"origins": {origin}})

        if "train_pool" in self.include:
            for r in pd.read_parquet(self.root / "finance/data/source/train_pool_v2.parquet").itertuples():
                add(r.doc_title, r.context, "train_pool")
        for split in ("dev", "final"):
            if split in self.include:
                for _, r in self._locked(split):
                    add(r.doc_title, r.context, split)
        self._docs = list(seen.values())
        return self._docs

    def queries(self, split: str) -> list[Query]:
        return [Query(qid=rid, text=r.question.strip(), gold_doc_ids=(_doc_id(r.context),), split=split) for rid, r in self._locked(split)]

    def describe(self) -> dict:
        return {"adapter": self.name, "include": list(self.include)}
