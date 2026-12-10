"""어댑터 공장. 새 데이터셋(korag_law, findart 등)은 DatasetAdapter를 구현한 뒤 아래 표에 이름만 추가한다."""
from .base import DatasetAdapter
from .finance import FinanceAdapter
from .korag_admin import KoragAdminAdapter

REGISTRY = {"finance": FinanceAdapter, "korag_admin": KoragAdminAdapter}


def build_adapter(dataset: str, cfg: dict) -> DatasetAdapter:
    if dataset not in REGISTRY:
        raise ValueError(f"등록되지 않은 데이터셋: {dataset} (등록됨: {sorted(REGISTRY)})")
    return REGISTRY[dataset](**cfg)
