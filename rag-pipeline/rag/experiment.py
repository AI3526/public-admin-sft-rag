"""실험 실행기.
  검색 실험:  uv run python -m rag.experiment retrieval --config ../experiments/configs/finance/retrieval/bm25_char23_title.json
  실제 입력:  uv run python -m rag.experiment context --config ../experiments/configs/korag_admin/context/e0_page_bm25.json
  결과 표:    uv run python -m rag.experiment report --dataset finance --kind retrieval
규칙: 튜닝은 개발(dev)로만 한다. 최종(final)은 설정을 고정한 뒤 한 번만 돌려야 하므로 --allow-final 을 줘야 실행된다."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from . import registry
from .adapters import build_adapter
from .answer_marks import AnswerMarks
from .chunking import chunk_documents
from .evaluation import evaluate_retrieval
from .retrievers import build_retriever


def run_retrieval(args) -> None:
    cfg = json.load(open(args.config, encoding="utf-8"))
    split = args.split or cfg.get("split", "dev")
    if split == "final" and not args.allow_final:
        sys.exit("최종(final) 질문으로 검색 설정을 반복 튜닝하면 안 됩니다(D27). 설정을 고정했고 한 번만 실행하는 경우에만 --allow-final 을 붙이세요.")
    name = args.name or cfg.get("name", Path(args.config).stem)
    root = cfg.get("project_root", "..")
    adapter = build_adapter(cfg["dataset"], {"project_root": root, **cfg.get("adapter", {})})
    docs = adapter.documents()
    chunks = chunk_documents(docs, cfg.get("chunking", {"strategy": "whole"}))
    retriever = build_retriever(cfg["retriever"])
    retriever.build(chunks)
    queries = adapter.queries(split)
    marks = None
    if cfg.get("answer_marks"):   # 엄격 지표(hit_ans@k)용: 잠근 판정 기준의 수치 토큰. 설정에 keyfacts 경로를 적었을 때만
        am = cfg["answer_marks"]
        marks = AnswerMarks.from_keyfacts(str(Path(root) / am["keyfacts"]), am.get("id_prefix", "korag:"))
    metrics, items = evaluate_retrieval(retriever, queries, cfg.get("k_values", [1, 3, 5, 10]), group_fn=getattr(adapter, "group_fn", None),
                                        answer_marks=marks, chunk_by_id={c.chunk_id: c for c in chunks} if marks else None)
    metrics.update({"n_docs": len(docs), "n_chunks": len(chunks)})
    full_cfg = {**cfg, "split": split, "resolved": {"adapter": adapter.describe(), "retriever": retriever.describe()}}
    run_dir = registry.save_run(Path(root) / "experiments", dataset=cfg["dataset"], kind="retrieval", split=split, name=name, config=full_cfg,
                                metrics=metrics, items=items, note=cfg.get("note", ""))
    print(f"[{name}] {split} {metrics['n_queries']}문항 / 문서 {len(docs)} 조각 {len(chunks)}")
    print("  " + "  ".join(f"{k}={v}" for k, v in metrics.items() if k.startswith("hit") and "hits" not in k or k == "mrr"))
    print("  저장:", run_dir)


def run_context(args) -> None:
    """실제 입력 실험: 검색 → 문맥 만들기(한도·쪽 수·expand 적용)까지만 돌려, 모델에 **실제로 보낼 입력**에 정답이 들어 있는지 잰다(모델 호출 없음)."""
    from .context import ContextBuilder, build_counter
    from .prompts import get_prompt
    cfg = json.load(open(args.config, encoding="utf-8"))
    split = args.split or cfg.get("split", "dev")
    if split == "final" and not args.allow_final:
        sys.exit("최종(final) 질문으로 검색·입력 설정을 반복 튜닝하면 안 됩니다. 설정을 고정했고 한 번만 실행하는 경우에만 --allow-final 을 붙이세요.")
    name = args.name or cfg.get("name", Path(args.config).stem)
    root = cfg.get("project_root", "..")
    adapter = build_adapter(cfg["dataset"], {"project_root": root, **cfg.get("adapter", {})})
    docs = adapter.documents()
    chunks = chunk_documents(docs, cfg.get("chunking", {"strategy": "whole"}))
    retriever = build_retriever(cfg["retriever"])
    retriever.build(chunks)
    chunk_by_id = {c.chunk_id: c for c in chunks}
    ctx = cfg.get("context", {})
    counter = build_counter(ctx.get("counter"))
    builder = ContextBuilder(counter, max_input_tokens=ctx.get("max_input_tokens", 1664), max_pages=ctx.get("max_pages", 2),
                             expand=ctx.get("expand", "none"), neighbors=ctx.get("neighbors", 1))
    if builder.expand != "none":
        builder.index(chunks, chunk_documents(docs, {"strategy": "whole"}))
    system = get_prompt(cfg.get("prompt", {}).get("version", "v1")).system
    marks = None
    if cfg.get("answer_marks"):
        am = cfg["answer_marks"]
        marks = AnswerMarks.from_keyfacts(str(Path(root) / am["keyfacts"]), am.get("id_prefix", "korag:"))
    k = cfg.get("retrieve_k", 5)
    items, n_gold, n_ans, n_ans_eval, toks, n_trunc, n_one = [], 0, 0, 0, [], 0, 0
    for q in adapter.queries(split):
        hits = retriever.retrieve(q.text, k)
        extra = counter.count(system) + counter.count(q.text) + 16
        built = builder.build(hits, chunk_by_id, extra_tokens=extra)
        has_gold = any(c.doc_id in q.gold_doc_ids for c in built.chunks)
        has_ans = marks.check(q.qid, built.text) if marks is not None else None
        n_tokens = counter.count(system) + counter.count(built.text) + counter.count(q.text)
        n_gold += int(has_gold)
        if has_ans is not None:
            n_ans_eval += 1
            n_ans += int(has_ans)
        toks.append(n_tokens)
        n_trunc += int(built.truncated)
        n_one += int(len(built.chunks) == 1)
        items.append({"qid": q.qid, "input_has_gold_page": has_gold, "input_has_answer": has_ans, "n_input_pages": len(built.chunks),
                      "input_tokens": n_tokens, "truncated": built.truncated, "used": [c.chunk_id for c in built.chunks], "dropped": built.dropped})
    n = len(items)
    metrics = {"n_queries": n, "input_has_gold_page": n_gold, "input_has_gold_page_rate": round(n_gold / n, 4), "mean_input_tokens": round(sum(toks) / n, 1),
               "max_input_tokens": max(toks), "n_truncated": n_trunc, "n_one_page_input": n_one, "n_docs": len(docs), "n_chunks": len(chunks)}
    if n_ans_eval:
        metrics.update({"input_has_answer": n_ans, "n_ans_eval": n_ans_eval, "input_has_answer_rate": round(n_ans / n_ans_eval, 4)})
    full_cfg = {**cfg, "split": split, "resolved": {"adapter": adapter.describe(), "retriever": retriever.describe(),
                "context": {"expand": builder.expand, "neighbors": builder.neighbors, "max_pages": builder.max_pages, "max_input_tokens": builder.max_input, "counter": counter.describe()}}}
    run_dir = registry.save_run(Path(root) / "experiments", dataset=cfg["dataset"], kind="context", split=split, name=name, config=full_cfg,
                                metrics=metrics, items=items, note=cfg.get("note", ""))
    print(f"[{name}] {split} {n}문항 / 입력에 정답 쪽 {n_gold}/{n}" + (f" / 정답 수치 {n_ans}/{n_ans_eval}" if n_ans_eval else "") + f" / 입력 토큰 평균 {metrics['mean_input_tokens']} 최대 {metrics['max_input_tokens']} / 1쪽만 {n_one}")
    print("  저장:", run_dir)


def run_report(args) -> None:
    rows = registry.report(Path(args.project_root) / "experiments", args.dataset, args.kind, args.split)
    if not rows:
        print("기록이 없습니다.")
        return
    cols = list(rows[0].keys())
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))


def main() -> None:
    p = argparse.ArgumentParser(prog="rag.experiment")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--config", required=True)
    r.add_argument("--name")
    r.add_argument("--split", choices=["dev", "final"])
    r.add_argument("--allow-final", action="store_true")
    r.set_defaults(fn=run_retrieval)
    c = sub.add_parser("context")
    c.add_argument("--config", required=True)
    c.add_argument("--name")
    c.add_argument("--split", choices=["dev", "final"])
    c.add_argument("--allow-final", action="store_true")
    c.set_defaults(fn=run_context)
    q = sub.add_parser("report")
    q.add_argument("--dataset")
    q.add_argument("--kind")
    q.add_argument("--split")
    q.add_argument("--project-root", default="..")
    q.set_defaults(fn=run_report)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
