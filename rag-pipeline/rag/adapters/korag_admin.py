"""KoRAG 행정 어댑터.
창고: 행정 PDF 전부(학습 쪽 + 평가 쪽)를 쪽 단위로. 한 쪽이 문서 한 건이다(doc_id = "<파일명>#<쪽>"). `korag/scripts/59_build_corpus.py`가 만든 JSONL을 읽는다.
질문: 개발(dev)은 `dev_selected.json`의 문항(질문 글과 정답 쪽 id만, 참고 답변 없음). 최종(final)은 확정 후 `final_selected.json`이 생기면 사용한다.
text_field: "text"(기본 추출) 또는 "text_tables"(표 인식 본문을 덧붙인 것) → 추출 방식 실험용."""
from __future__ import annotations
import json
from pathlib import Path
from ..schema import Document, Query
from .base import DatasetAdapter


class KoragAdminAdapter(DatasetAdapter):
    name = "korag_admin"

    def __init__(self, project_root: str = "..", text_field: str = "text", include_pools: tuple[str, ...] = ("train", "val"), corpus_path: str | None = None):
        self.root = Path(project_root) / "korag/data"
        self.corpus_path = Path(corpus_path) if corpus_path else self.root / "source" / "corpus_pages.jsonl"   # korag_v3/data/source/corpus_pages.jsonl 등 직접 지정 가능
        self.text_field = text_field
        self.include_pools = tuple(include_pools)
        self._docs: list[Document] | None = None

    def group_fn(self, doc_id: str) -> str:
        return doc_id.rsplit("#", 1)[0]  # 파일 단위

    def documents(self) -> list[Document]:
        if self._docs is None:
            docs = []
            for line in open(self.corpus_path, encoding="utf-8"):
                r = json.loads(line)
                if r["pool"] not in self.include_pools:
                    continue
                title = r["file"][:-4] if r["file"].lower().endswith(".pdf") else r["file"]
                docs.append(Document(doc_id=f"{r['file']}#{r['page']}", title=title, text=r[self.text_field], source=r["file"], page=r["page"], metadata={"pool": r["pool"]}))
            self._docs = docs
        return self._docs

    def queries(self, split: str) -> list[Query]:
        import csv
        if split == "dev":
            ids = json.load(open(self.root / "locked" / "dev_selected.json", encoding="utf-8"))["dev_ids"]
            src = self.root / "candidates" / "train_candidates_verified.csv"
        elif split == "final":
            f = self.root / "locked" / "final_selected.json"
            if not f.exists():
                raise FileNotFoundError("최종 평가 문항이 아직 확정되지 않았습니다(final_selected.json 없음).")
            ids = json.load(open(f, encoding="utf-8"))["ids"]
            src = self.root / "candidates" / "final_candidates_verified.csv"
        else:
            raise ValueError(split)
        rows = {str(int(r["id"])): r for r in csv.DictReader(open(src, encoding="utf-8-sig", newline=""))}
        ov = self.root / "locked" / "final_page_overrides.json"
        ovd = json.load(open(ov, encoding="utf-8")) if split == "final" and ov.exists() else {}
        overrides = {k: v for k, v in ovd.items() if k.isdigit()}
        gold_pages = ovd.get("gold_pages", {})
        return [Query(qid=f"korag:{i}", text=rows[str(i)]["question"].strip(), gold_doc_ids=tuple(f"{rows[str(i)]['doc']}#{int(pg)}" for pg in gold_pages.get(str(i), [overrides.get(str(i), float(rows[str(i)]['mapped_page']))])) , split=split,
                      metadata={"qtype": rows[str(i)]["qtype"]}) for i in ids]

    def describe(self) -> dict:
        return {"adapter": self.name, "text_field": self.text_field, "pools": list(self.include_pools)}
