"""시험·시연 점검용 가짜 생성기. 네트워크 없이 서비스 흐름을 확인할 때 쓴다(튜터 Endpoint가 꺼져 있을 때도 가능)."""
from __future__ import annotations
import time
from typing import Callable
from .base import GenerationResult, Generator


class FakeGenerator(Generator):
    def __init__(self, reply: str | Callable[[list[dict]], str] = "[답변]: 시험용 응답입니다.\n[출처]: 없음", model: str = "fake-model"):
        self.reply, self.model = reply, model
        self.calls: list[list[dict]] = []

    async def generate(self, messages: list[dict]) -> GenerationResult:
        self.calls.append(messages)
        t0 = time.perf_counter()
        text = self.reply(messages) if callable(self.reply) else self.reply
        return GenerationResult(text=text, model=self.model, latency_s=round(time.perf_counter() - t0, 6), usage={}, settings={})

    def describe(self) -> dict:
        return {"type": "fake", "model": self.model}
