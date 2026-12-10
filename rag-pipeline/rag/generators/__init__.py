"""생성기 공장. 새 모델 호출 방식은 Generator 모양으로 만든 뒤 아래 표에 이름만 추가한다."""
from .base import GenerationError, GenerationResult, Generator
from .fake import FakeGenerator
from .vllm_chat import VLLMChatGenerator

REGISTRY = {"vllm_chat": VLLMChatGenerator, "fake": FakeGenerator}


def build_generator(cfg: dict, **kwargs) -> Generator:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in REGISTRY:
        raise ValueError(f"등록되지 않은 생성기: {kind} (등록됨: {sorted(REGISTRY)})")
    return REGISTRY[kind](**cfg, **kwargs)
