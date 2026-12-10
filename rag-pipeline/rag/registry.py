"""실험 기록 보관소. 실행할 때마다 한 폴더에 설정·지표·문항별 결과를 저장하고 registry.csv에 한 줄을 남긴다.
폴더: experiments/runs/<데이터셋>/<종류>/<run_id>/  (config.json, metrics.json, items.jsonl)
종류(kind): retrieval(검색), prompt(프롬프트), context(문맥 구성), e2e(검색+모델 전체) 등. 새 종류는 이름만 쓰면 된다."""
from __future__ import annotations
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

COLUMNS = ["run_id", "created", "dataset", "kind", "split", "name", "config_hash", "n_queries", "metrics_json", "config_json", "note"]


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:8]


def save_run(exp_dir: Path, *, dataset: str, kind: str, split: str, name: str, config: dict, metrics: dict, items: list[dict], note: str = "") -> Path:
    ch = config_hash(config)
    now = datetime.now()
    run_id = f"{now:%Y%m%d-%H%M%S}-{ch}"
    run_dir = exp_dir / "runs" / dataset / kind / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(run_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    reg = exp_dir / "registry.csv"
    new = not reg.exists()
    with open(reg, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({"run_id": run_id, "created": now.isoformat(timespec="seconds"), "dataset": dataset, "kind": kind, "split": split, "name": name,
                    "config_hash": ch, "n_queries": metrics.get("n_queries", ""), "metrics_json": json.dumps(metrics, ensure_ascii=False),
                    "config_json": json.dumps(config, ensure_ascii=False), "note": note})
    return run_dir


def report(exp_dir: Path, dataset: str | None = None, kind: str | None = None, split: str | None = None, keys: list[str] | None = None) -> list[dict]:
    reg = exp_dir / "registry.csv"
    if not reg.exists():
        return []
    rows = []
    for r in csv.DictReader(open(reg, encoding="utf-8-sig", newline="")):
        if (dataset and r["dataset"] != dataset) or (kind and r["kind"] != kind) or (split and r["split"] != split):
            continue
        m = json.loads(r["metrics_json"])
        rows.append({"created": r["created"][5:16], "dataset": r["dataset"], "kind": r["kind"], "split": r["split"], "name": r["name"], "run_id": r["run_id"],
                     **{k: m.get(k, "") for k in (keys or ["hit@1", "hit@3", "hit@5", "mrr"])}})
    return rows
