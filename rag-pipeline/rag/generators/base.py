"""답변 생성기(모델 호출)의 공통 모양. 기본 모델, 팀 학습 모델, 가짜 응답(시험용)이 모두 이 모양을 지키므로 설정으로 갈아 끼운다."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class GenerationError(Exception):
    """모델 호출 실패. status_code는 서비스가 사용자에게 돌려줄 HTTP 상태, message는 사용자에게 보여 줘도 되는 설명(토큰·주소는 넣지 않는다)."""
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code, self.message = status_code, message


@dataclass
class GenerationResult:
    text: str
    model: str
    latency_s: float
    usage: dict = field(default_factory=dict)      # prompt_tokens, completion_tokens 등(서버가 알려 준 것만)
    settings: dict = field(default_factory=dict)   # 실제로 보낸 생성 설정(기록용)


class Generator(ABC):
    @abstractmethod
    async def generate(self, messages: list[dict]) -> GenerationResult: ...

    @abstractmethod
    def describe(self) -> dict:
        """기록에 남길 설정 요약(주소와 토큰은 넣지 않는다)."""

    async def aclose(self) -> None:
        pass
