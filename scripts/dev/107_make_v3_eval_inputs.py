"""v3 개발 문항(keyfacts 27)과 개발 엣지 58개의 모델 입력 만들기. 입력 형식은 D64·D65(하이브리드 검색, 쪽 단위, 3,712토큰, 머리글 `[문서N] 파일명 (N쪽)`), 학습 입력과 같은 방법.
검색 대상은 **코퍼스 전체**(서비스와 같게). 질문 글만 검색에 쓴다. 정답·기대 행동·함정은 입력 파일에 넣지 않는다.
잠금 파일이 있으면 그것을, 없으면 초안을 읽는다(--locked-only를 주면 잠금 파일만).
출력: korag_v3/colab/upload/dev_v3_inputs.jsonl, dev_v3_edge_inputs.jsonl (row_id, question, context) / korag_v3/data/results/dev/dev_v3_inputs_meta.json (Colab에 안 올림: 근거 쪽이 입력에 들었는지)
실행(rag-pipeline 폴더에서):
  uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 python -X utf8 ../korag_v3/scripts/dev/107_make_v3_eval_inputs.py"""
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
V3 = '../korag_v3'; LK = f'{V3}/data/locked'; CD = f'{V3}/data/candidates/dev'
SYSTEM = get_prompt('v3').system
BUDGET, RESERVE = 3712, 150
if os.path.exists(f'{LK}/dev_v3_locked.json'): kf, eg, src = json.load(open(f'{LK}/dev_v3_locked.json', encoding='utf-8')), json.load(open(f'{LK}/dev_v3_edge_locked.json', encoding='utf-8')), '잠금 파일'
else:
    assert '--locked-only' not in sys.argv, '잠금 파일이 없습니다'
    kf, eg, src = json.load(open(f'{CD}/dev_v3_keyfacts_draft.json', encoding='utf-8')), json.load(open(f'{CD}/dev_v3_edge_draft.json', encoding='utf-8')), '초안(잠금 전)'
dev = [i for i in kf['items'] if not i['eval_role'].startswith('예비')]
print('읽은 곳:', src, '/ 개발', len(dev), '엣지', len(eg['items']))
docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in E.pages.items()]
counter = ApproxCounter(0.95)
chunks = chunk_documents(docs, {'strategy': 'whole'}, counter.count); cby = {c.chunk_id: c for c in chunks}
retr = HybridRetriever([BM25Retriever(index_title=True), D.DenseRetriever('kure')], rrf_k=60, candidates=50); retr.build(chunks)
builder = ContextBuilder(counter, max_input_tokens=BUDGET, max_pages=99, reserve_tokens=RESERVE)
def make(items, fname, id_key='id'):
    rows, meta = [], []
    for it in items:
        q = it['question'].strip()
        hits = retr.retrieve(q, 60)
        ctx = builder.build(hits, cby, extra_tokens=counter.count(SYSTEM) + counter.count(q) + 16)
        used = [(c.source, c.page) for c in ctx.chunks]
        rows.append({'row_id': it[id_key], 'question': q, 'context': ctx.text})
        gold = [(e['doc'], e['page']) for e in it.get('evidence', [])]
        meta.append({'row_id': it[id_key], 'n_pages': len(used), 'gold_pages': gold, 'gold_in_input': (all(g in used for g in gold) if gold else None),
                     'gold_rank': [used.index(g) + 1 if g in used else None for g in gold], 'truncated': ctx.truncated,
                     'edge_type': it.get('edge_type'), 'expected_action': it.get('expected_action')})
    os.makedirs('../korag_v3/colab/upload', exist_ok=True)
    with open(f'../korag_v3/colab/upload/{fname}', 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return rows, meta
r1, m1 = make(dev, 'dev_v3_inputs.jsonl'); r2, m2 = make(eg['items'], 'dev_v3_edge_inputs.jsonl')
os.makedirs(f'{V3}/data/results/dev', exist_ok=True)
json.dump({'source': src, 'budget': BUDGET, 'dev': m1, 'edge': m2}, open(f'{V3}/data/results/dev/dev_v3_inputs_meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for name, m in (('개발', m1), ('엣지(답함·부분)', [x for x in m2 if x['gold_pages']])):
    print(f"{name}: {len(m)}개 / 근거 쪽이 모두 입력에 든 문항 {sum(bool(x['gold_in_input']) for x in m)} / 입력 쪽 수 평균 {sum(x['n_pages'] for x in m) / len(m):.1f}")
print('엣지 전체', len(m2), '(거절형 근거 없음 포함)')
