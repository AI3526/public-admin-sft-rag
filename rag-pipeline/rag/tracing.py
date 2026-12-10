"""관측(트레이스) 연결부. 서비스는 Tracer만 알고, 실제로 어디에 기록할지(Langfuse, 메모리, 없음)는 설정으로 고른다.
요청 하나 = Trace 하나, 안의 처리 단계 = Span(project3 아키텍처 문서의 구성). 키·토큰은 기록하지 않는다."""
from __future__ import annotations
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Iterator


class SpanHandle(ABC):
    @abstractmethod
    def update(self, **fields: Any) -> None:
        """output, metadata, usage, model 등을 덧붙인다."""


class Tracer(ABC):
    @abstractmethod
    def trace(self, name: str, input: Any = None, metadata: dict | None = None):
        """요청 하나. `with tracer.trace(...) as t:` 로 쓴다."""

    @abstractmethod
    def span(self, name: str, input: Any = None, metadata: dict | None = None, kind: str = "span"):
        """처리 단계 하나. kind는 span 또는 generation(모델 호출)."""

    def flush(self) -> None:
        pass


class _NullHandle(SpanHandle):
    def update(self, **fields: Any) -> None:
        pass


class NullTracer(Tracer):
    """아무것도 기록하지 않는다(기본값)."""
    @contextmanager
    def trace(self, name, input=None, metadata=None) -> Iterator[SpanHandle]:
        yield _NullHandle()

    @contextmanager
    def span(self, name, input=None, metadata=None, kind="span") -> Iterator[SpanHandle]:
        yield _NullHandle()


class _MemHandle(SpanHandle):
    def __init__(self, record: dict):
        self.record = record

    def update(self, **fields: Any) -> None:
        self.record.update(fields)


class InMemoryTracer(Tracer):
    """시험용: 호출 순서를 리스트에 쌓는다."""
    def __init__(self):
        self.events: list[dict] = []

    @contextmanager
    def trace(self, name, input=None, metadata=None) -> Iterator[SpanHandle]:
        rec = {"type": "trace", "name": name, "input": input, "metadata": metadata or {}}
        self.events.append(rec)
        yield _MemHandle(rec)

    @contextmanager
    def span(self, name, input=None, metadata=None, kind="span") -> Iterator[SpanHandle]:
        rec = {"type": kind, "name": name, "input": input, "metadata": metadata or {}}
        self.events.append(rec)
        yield _MemHandle(rec)


def build_tracer(cfg: dict | None) -> Tracer:
    cfg = dict(cfg or {"type": "null"})
    kind = cfg.pop("type")
    if kind == "null":
        return NullTracer()
    if kind == "memory":
        return InMemoryTracer()
    if kind == "langfuse":
        from .tracing_langfuse import LangfuseTracer   # 2단계에서 추가(키는 환경변수에서 읽는다)
        return LangfuseTracer(**cfg)
    raise ValueError(f"알 수 없는 트레이서: {kind}")
