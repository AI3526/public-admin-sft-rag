"""Langfuse 연결(Tracer 구현). 요청 하나 = Trace 하나, 검색·문맥 만들기·답변 생성·출처 정하기 = 그 안의 단계(span/generation).
키와 주소는 환경변수에서 읽는다: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST(또는 LANGFUSE_BASE_URL). 코드·로그·기록에는 남기지 않는다.
기록이 실패해도(네트워크 등) 서비스 답변은 막지 않는다. 설정: {"type": "langfuse", "release": "<모델 커밋 등>", "environment": "demo"}"""
from __future__ import annotations
import os
from contextlib import contextmanager
from typing import Any, Iterator
from .tracing import SpanHandle, Tracer

_USAGE_KEYS = {"prompt_tokens": "input", "completion_tokens": "output", "total_tokens": "total"}


class _Handle(SpanHandle):
    def __init__(self, obs, kind: str):
        self.obs, self.kind = obs, kind

    def update(self, **fields: Any) -> None:
        try:
            f = dict(fields)
            usage = f.pop("usage", None)
            if usage and self.kind == "generation":
                f["usage_details"] = {_USAGE_KEYS[k]: int(v) for k, v in usage.items() if k in _USAGE_KEYS and isinstance(v, (int, float))}
            if self.kind != "generation":
                f.pop("model", None)
            self.obs.update(**f)
        except Exception:
            pass   # 기록 실패는 서비스에 영향을 주지 않는다


class _NoHandle(SpanHandle):
    def update(self, **fields: Any) -> None:
        pass


class LangfuseTracer(Tracer):
    def __init__(self, release: str | None = None, environment: str | None = None, **_ignored):
        for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
            if not os.environ.get(k, "").strip():
                raise ValueError(f"환경변수 {k}를 .env에 넣으세요(Langfuse 프로젝트 설정의 API Keys).")
        if not (os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")):
            os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com"
        if environment:
            os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", environment)
        if release:
            os.environ.setdefault("LANGFUSE_RELEASE", release)
        from langfuse import Langfuse
        self.client = Langfuse()
        self.last_trace_id: str | None = None

    @contextmanager
    def _obs(self, name, input, metadata, kind) -> Iterator[SpanHandle]:
        try:
            cm = self.client.start_as_current_observation(name=name, as_type="generation" if kind == "generation" else "span", input=input, metadata=metadata or None)
            obs = cm.__enter__()
        except Exception:
            yield _NoHandle()
            return
        try:
            yield _Handle(obs, kind)
        except BaseException as e:
            try:
                obs.update(level="ERROR", status_message=str(e)[:300])
            except Exception:
                pass
            cm.__exit__(type(e), e, e.__traceback__)
            raise
        else:
            if kind == "trace":
                try:
                    self.last_trace_id = obs.trace_id
                except Exception:
                    pass
            cm.__exit__(None, None, None)

    def trace(self, name: str, input: Any = None, metadata: dict | None = None):
        return self._obs(name, input, metadata, "trace")

    def span(self, name: str, input: Any = None, metadata: dict | None = None, kind: str = "span"):
        return self._obs(name, input, metadata, kind)

    def flush(self) -> None:
        try:
            self.client.flush()
        except Exception:
            pass
