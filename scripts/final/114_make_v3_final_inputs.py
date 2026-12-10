"""최종 평가 61문항의 모델 입력 만들기. 방식은 개발 입력(107)과 똑같다: 하이브리드 검색(BM25+KURE, RRF), 쪽 단위, 3,712토큰, 머리글 `[문서N] 파일명 (N쪽)`, 코퍼스 전체에서 검색.
질문 글만 검색에 쓰고 정답·근거는 입력 파일에 넣지 않는다. 잠금 파일(final_v3_locked.json)을 읽기만 한다.
출력: korag_v3/colab/upload/final_v3_inputs.jsonl (row_id=final_no, question, context) / korag_v3/data/results/final/final_v3_inputs_meta.json (근거 쪽이 입력에 들었는지; Colab에 안 올림)
실행(rag-pipeline 폴더에서): uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 python -X utf8 ../korag_v3/scripts/final/114_make_v3_final_inputs.py"""
import sys, os, json, importlib.util
sys.path.insert(0, '.')
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D = load('../korag_v3/scripts/common/102_dense_experiment.py', 'exp102'); E = D.E
from rag.schema import Document
from rag.chunking import chunk_documents
from rag.context import ApproxCounter, ContextBuilder
from rag.prompts import get_prompt
from rag.retrievers.bm25 import BM25Retriever
from rag.retrievers.hybrid import HybridRetriever
V3 = '../korag_v3'
SYSTEM = get_prompt('v3').system
BUDGET, RESERVE = 3712, 150
items = json.load(open(f'{V3}/data/locked/final_v3_locked.json', encoding='utf-8'))['items']
assert len(items) == 61
docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in E.pages.items()]
counter = ApproxCounter(0.95)
chunks = chunk_documents(docs, {'strategy': 'whole'}, counter.count); cby = {c.chunk_id: c for c in chunks}
retr = HybridRetriever([BM25Retriever(index_title=True), D.DenseRetriever('kure')], rrf_k=60, candidates=50); retr.build(chunks)
builder = ContextBuilder(counter, max_input_tokens=BUDGET, max_pages=99, reserve_tokens=RESERVE)
rows, meta = [], []
for it in items:
    q = it['question'].strip()
    ctx = builder.build(retr.retrieve(q, 60), cby, extra_tokens=counter.count(SYSTEM) + counter.count(q) + 16)
    used = [(c.source, c.page) for c in ctx.chunks]
    rows.append({'row_id': it['final_no'], 'question': q, 'context': ctx.text})
    gold = [(e['doc'], e['page']) for e in it.get('evidence', [])]
    meta.append({'row_id': it['final_no'], 'id': it['id'], 'kind': it.get('kind'), 'n_pages': len(used), 'gold_pages': gold,
                 'gold_in_input': (all(g in used for g in gold) if gold else None), 'truncated': ctx.truncated})
os.makedirs(f'{V3}/colab/upload', exist_ok=True); os.makedirs(f'{V3}/data/results/final', exist_ok=True)
with open(f'{V3}/colab/upload/final_v3_inputs.jsonl', 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
json.dump({'budget': BUDGET, 'items': meta}, open(f'{V3}/data/results/final/final_v3_inputs_meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
withg = [m for m in meta if m['gold_pages']]
print(f"최종 {len(rows)}문항 / 근거 있는 문항 {len(withg)} 중 근거 쪽이 모두 입력에 든 문항 {sum(bool(m['gold_in_input']) for m in withg)} / 입력 쪽 수 평균 {sum(m['n_pages'] for m in meta) / len(meta):.1f}")
