"""파이프라인 전체가 공유하는 데이터 모양. 어댑터가 원본을 이 모양으로 바꿔 주면 나머지 부품은 데이터셋을 몰라도 된다."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """검색 창고에 넣는 원문 한 건. 제목·본문·출처만 가진다. (질문과 참고 답변은 여기 없다)"""
    doc_id: str
    title: str
    text: str
    source: str = ""            # 출처(파일명, 문서 제목 등). 화면에 보여 줄 값
    page: int | None = None     # PDF 데이터셋용(1부터 시작)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """색인하는 단위. 문서를 통째로 둘 수도, 잘라서 여러 개로 둘 수도 있다."""
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str = ""
    page: int | None = None
    # --- 청크 메타데이터(rag-pipeline/docs/chunk-metadata.md). 모두 기본값이 있어 예전 코드와 호환된다 ---
    chunk_index: int = 0            # 같은 문서(쪽) 안에서 몇 번째 조각인지(0부터)
    n_chunks: int = 1               # 그 문서(쪽)가 몇 조각으로 나뉘었는지
    char_start: int = 0             # 문서 본문에서 조각이 시작하는 위치(글자)
    char_end: int = 0               # 끝 위치(글자, 미포함)
    token_count: int | None = None  # 토큰 수(세는 방식을 줬을 때만)
    parent_id: str = ""             # 조각이 속한 문서(쪽) ID. 작은 조각으로 찾고 쪽 전체를 보낼 때 쓴다
    pool: str = ""                  # train | val 등 문서가 속한 분할(평가 문서가 섞이는 사고 방지)
    chunking_version: str = ""      # 조각내기 설정의 해시
    corpus_version: str = ""        # 검색 창고(문서 목록)의 해시


@dataclass(frozen=True)
class Query:
    """평가용 질문. 정답 문서 ID만 가진다. 참고 답변은 의도적으로 필드가 없다(검색 평가에 필요 없고, 섞이는 사고를 막는다)."""
    qid: str
    text: str
    gold_doc_ids: tuple[str, ...]
    split: str                  # "dev" | "final"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int                   # 1부터
