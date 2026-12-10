from __future__ import annotations
from abc import ABC, abstractmethod
from ..schema import Document, Query


class DatasetAdapter(ABC):
    """데이터셋마다 새로 쓰는 유일한 부분. 원본을 공통 모양(Document, Query)으로 바꿔 주면 된다.
    규칙: documents()에는 제목·본문·출처만 담는다. 질문과 참고 답변은 넣지 않는다.
    queries(split)은 질문 글과 정답 문서 ID만 돌려준다(참고 답변은 채점 단계에서 따로 읽는다)."""
    name: str

    @abstractmethod
    def documents(self) -> list[Document]: ...

    @abstractmethod
    def queries(self, split: str) -> list[Query]: ...

    def describe(self) -> dict:
        return {"adapter": self.name}
