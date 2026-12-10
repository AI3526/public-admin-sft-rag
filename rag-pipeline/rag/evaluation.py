"""검색 평가: 모델을 부르지 않고 '정답 문서가 상위 k개 안에 있는가'만 잰다(hit@k, MRR)."""
from __future__ import annotations
from .retrievers.base import Retriever
from .schema import Query


def evaluate_retrieval(retriever: Retriever, queries: list[Query], k_values: list[int], query_fn=lambda q: q.text, group_fn=None,
                       answer_marks=None, chunk_by_id=None):
    """hit@k = 정답 쪽의 조각이 상위 k개(쪽 기준)에 있는가(관대한 기준). group_fn이 있으면 같은 파일을 맞췄는지(hit_file@k)도 함께 잰다.
    answer_marks(AnswerMarks)와 chunk_by_id를 주면 hit_ans@k(엄격한 기준)도 잰다: 상위 k개 **조각** 안에 정답 수치가 실제로 들어 있는가.
    수치가 없어 판정할 수 없는 문항은 hit_ans@k의 분모에서 뺀다(n_ans_eval)."""
    kmax = max(k_values)
    items, hits_at = [], {k: 0 for k in k_values}
    g_hits = {k: 0 for k in k_values}
    rr_sum = 0.0
    a_hits = {k: 0 for k in k_values}
    n_ans = 0
    for q in queries:
        raw = retriever.retrieve(query_fn(q), kmax * 5)  # 조각이 같은 문서에서 겹칠 수 있어 넉넉히 가져온 뒤 문서 기준으로 정리
        ranked_docs: list[str] = []
        for h in raw:
            if h.doc_id not in ranked_docs:
                ranked_docs.append(h.doc_id)
        ranked_docs = ranked_docs[:kmax]
        rank = next((i for i, d in enumerate(ranked_docs, 1) if d in q.gold_doc_ids), None)
        for k in k_values:
            hits_at[k] += int(rank is not None and rank <= k)
        rr_sum += (1 / rank) if rank else 0.0
        item = {"qid": q.qid, "query": query_fn(q), "gold_doc_ids": list(q.gold_doc_ids), "gold_rank": rank, "top_doc_ids": ranked_docs[:5]}
        if group_fn:
            ranked_g: list[str] = []
            for h in raw:
                g = group_fn(h.doc_id)
                if g not in ranked_g:
                    ranked_g.append(g)
            gold_g = {group_fn(x) for x in q.gold_doc_ids}
            grank = next((i for i, g in enumerate(ranked_g[:kmax], 1) if g in gold_g), None)
            for k in k_values:
                g_hits[k] += int(grank is not None and grank <= k)
            item["gold_file_rank"] = grank
        if answer_marks is not None and chunk_by_id is not None and answer_marks.evaluable(q.qid):
            n_ans += 1
            arank = next((i for i, h in enumerate(raw[:kmax], 1) if answer_marks.check(q.qid, chunk_by_id[h.chunk_id].text)), None)
            for k in k_values:
                a_hits[k] += int(arank is not None and arank <= k)
            item["answer_chunk_rank"] = arank
        items.append(item)
    n = len(queries)
    metrics = {f"hit@{k}": round(hits_at[k] / n, 4) for k in k_values}
    if group_fn:
        metrics.update({f"hit_file@{k}": round(g_hits[k] / n, 4) for k in k_values})
    if n_ans:
        metrics.update({f"hit_ans@{k}": round(a_hits[k] / n_ans, 4) for k in k_values})
        metrics["n_ans_eval"] = n_ans
    metrics.update({"mrr": round(rr_sum / n, 4), "n_queries": n, **{f"hits@{k}": hits_at[k] for k in k_values}})
    return metrics, items
