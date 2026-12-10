from __future__ import annotations
from abc import ABC, abstractmethod
from ..schema import Chunk, Hit


class Retriever(ABC):
    """검색기의 공통 모양: 조각 목록으로 색인을 만들고(build), 질문으로 상위 k개를 찾는다(retrieve).
    BM25, 벡터, 하이브리드가 모두 이 모양을 지키므로 설정값만 바꿔 갈아 끼울 수 있다."""

    @abstractmethod
    def build(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[Hit]: ...

    @abstractmethod
    def describe(self) -> dict:
        """실험 기록에 남길 설정 요약."""
