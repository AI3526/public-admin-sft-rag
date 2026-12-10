"""개발 엣지 중 답함·부분 답(C·D·E 37개)을 쪽 번호만으로 재는 추가 확인. 근거 쪽이 통째로 입력에 들어왔는지(쪽 전체를 앵커로 삼음)를 본다. 규칙 선택에는 쓰지 않는다.
실행(rag-pipeline 폴더에서): uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 python -X utf8 ../korag_v3/scripts/common/103_edge_pagehit.py"""
import sys, json, importlib.util
sys.path.insert(0, '.')
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D = load('../korag_v3/scripts/common/102_dense_experiment.py', 'exp102'); E = D.E
items = json.load(open('../korag_v3/data/candidates/dev/dev_v3_edge_draft.json', encoding='utf-8'))['items']
byname = {}
for (f, p), t in E.pages.items(): byname.setdefault(f[:-4] if f.lower().endswith('.pdf') else f, {})[(f, p)] = t
qs, miss = [], []
for it in items:
    if it['expected_action'] == 'abstain': continue
    anchors = []
    for ev in it.get('evidence') or []:
        d = ev['doc'][:-4] if ev['doc'].lower().endswith('.pdf') else ev['doc']
        pg = [(k, t) for k, t in byname.get(d, {}).items() if k[1] == ev['page']]
        if not pg: miss.append((it['id'], ev)); continue
        anchors.append((pg[0][0], 0, len(pg[0][1])))
    if anchors: qs.append(dict(id=it['id'], q=it['question'], anchors=anchors, weak=False, gold=[a[0] for a in anchors]))
print('엣지 답함·부분', len(qs), '쪽 못 찾음', miss, flush=True)
sets = {'edge': qs}
for n, key in [('edge_whole', None), ('edge_hybrid_kure', 'hybrid_kure'), ('edge_rerank_hybrid', 'rerank_hybrid')]:
    E.run_config(n, E.CONFIGS['whole'], sets, ret_factory=D.FACT[key] if key else None)
    r = json.load(open(E.OUT + f'chunk_exp_{n}.json', encoding='utf-8'))['results']['edge']
    ids = [x['id'] for x in r if not x['page_hit']]
    print(n, f"page_hit {sum(x['page_hit'] for x in r)}/{len(r)}  strict {sum(x['strict'] for x in r)}/{len(r)}  MRR {sum(1/x['rank'] for x in r if x['rank'])/len(r):.3f}  실패 {ids}", flush=True)
