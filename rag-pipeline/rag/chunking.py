"""문서를 색인 단위(Chunk)로 만든다. 방식은 설정에서 고른다.
- whole: 문서 하나를 조각 하나로(짧은 지문. 금융 기초 기본값, KoRAG 쪽 단위 기준선)
- fixed: 글자 수로 자르기(size, overlap)
- paragraph: 줄바꿈 단위 문단을 max_chars까지 묶기
의미 단위 자르기(semantic)는 긴 문서 데이터셋에서 필요해지면 여기에 방식을 추가한다.
조각마다 메타데이터(위치, 부모 문서, 분할, 설정·코퍼스 버전)를 채운다: rag-pipeline/docs/chunk-metadata.md"""
from __future__ import annotations
import hashlib
import json
from typing import Callable
from .schema import Chunk, Document


def config_version(cfg: dict) -> str:
    """조각내기 설정의 짧은 해시. 같은 설정이면 같은 값."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:8]


def corpus_version(docs: list[Document]) -> str:
    """검색 창고(문서 목록과 본문 길이)의 짧은 해시. 문서가 바뀌면 값이 달라진다."""
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda x: x.doc_id):
        h.update(f"{d.doc_id}\t{len(d.text)}\n".encode("utf-8"))
    return h.hexdigest()[:8]


def _split(d: Document, cfg: dict, strategy: str) -> list[tuple[str, int, int]]:
    """(조각 본문, 시작 위치, 끝 위치) 목록."""
    t = d.text
    if strategy == "whole":
        return [(t, 0, len(t))]
    if strategy == "fixed":
        size, overlap = int(cfg["size"]), int(cfg.get("overlap", 0))
        step = max(1, size - overlap)
        return [(t[i:i + size], i, min(len(t), i + size)) for i in range(0, max(1, len(t)), step)]
    if strategy == "paragraph":
        limit = int(cfg.get("max_chars", 450))
        parts: list[tuple[str, int, int]] = []
        cur, cur_start, cursor = "", 0, 0
        for para in (p.strip() for p in t.splitlines() if p.strip()):
            pos = t.find(para, cursor)
            pos = cursor if pos < 0 else pos
            cursor = pos + len(para)
            if cur and len(cur) + len(para) + 1 > limit:
                parts.append((cur, cur_start, cur_end))
                cur, cur_start = para, pos
            else:
                if not cur:
                    cur_start = pos
                cur = f"{cur}\n{para}" if cur else para
            cur_end = cursor
        if cur:
            parts.append((cur, cur_start, cur_end))
        return parts or [(t, 0, len(t))]
    raise ValueError(f"알 수 없는 조각내기 방식: {strategy}")


def chunk_documents(docs: list[Document], cfg: dict, counter: Callable[[str], int] | None = None) -> list[Chunk]:
    """counter(텍스트)→토큰 수를 주면 token_count도 채운다."""
    strategy = cfg.get("strategy", "whole")
    cver, kver = config_version(cfg), corpus_version(docs)
    out: list[Chunk] = []
    for d in docs:
        parts = _split(d, cfg, strategy)
        for i, (text, a, b) in enumerate(parts):
            out.append(Chunk(chunk_id=f"{d.doc_id}#{i}", doc_id=d.doc_id, title=d.title, text=text, source=d.source, page=d.page,
                             chunk_index=i, n_chunks=len(parts), char_start=a, char_end=b,
                             token_count=counter(text) if counter else None, parent_id=d.doc_id,
                             pool=str(d.metadata.get("pool", "")), chunking_version=cver, corpus_version=kver))
    return out
