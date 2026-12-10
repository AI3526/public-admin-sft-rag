"""v3 RAG 입력 형식 실험: 청크 크기·겹침별로 '정답 근거가 입력에 들어오는 비율'을 잰다. 계획은 korag_v3/docs/rag-experiment-plan.md.
실행(rag-pipeline 폴더에서): uv run python -X utf8 ../korag_v3/scripts/common/101_chunk_experiment.py [설정이름 ... | summary]
결과: korag_v3/data/results/common/chunk_exp_<설정>.json, 요약 chunk_exp_summary.md (summary 인자로 다시 만들 수 있음)"""
import sys, os, re, json, glob, time, itertools
sys.path.insert(0, '.')
from collections import defaultdict
from rag.schema import Document
from rag.chunking import chunk_documents
from rag.retrievers.bm25 import BM25Retriever
from rag.context import ContextBuilder, ApproxCounter

ROOT = '..'
OUT = f'{ROOT}/korag_v3/data/results/common/'
BUDGET, RESERVE, TOPK = 3712, 150, 60
CONFIGS = {
    'whole':        dict(chunk={'strategy': 'whole'}, budget=BUDGET, max_pages=99),
    'fixed400_0':   dict(chunk={'strategy': 'fixed', 'size': 400, 'overlap': 0}, budget=BUDGET, max_pages=99),
    'fixed400_60':  dict(chunk={'strategy': 'fixed', 'size': 400, 'overlap': 60}, budget=BUDGET, max_pages=99),
    'fixed800_0':   dict(chunk={'strategy': 'fixed', 'size': 800, 'overlap': 0}, budget=BUDGET, max_pages=99),
    'fixed800_120': dict(chunk={'strategy': 'fixed', 'size': 800, 'overlap': 120}, budget=BUDGET, max_pages=99),
    'fixed1500_0':  dict(chunk={'strategy': 'fixed', 'size': 1500, 'overlap': 0}, budget=BUDGET, max_pages=99),
    'fixed1500_225':dict(chunk={'strategy': 'fixed', 'size': 1500, 'overlap': 225}, budget=BUDGET, max_pages=99),
    'ref_service':  dict(chunk={'strategy': 'whole'}, budget=1664, max_pages=2),   # 참고: 지금 서비스 그대로
}

def nospace(s): return re.sub(r'\s+', '', s)

# ---------- 코퍼스 ----------
pages = {}
for l in open(f'{ROOT}/korag/data/source/corpus_pages.jsonl', encoding='utf-8'):
    r = json.loads(l); pages[(r['file'], r['page'])] = r['text']

def find_range(text, sentence):
    """공백을 무시하고 문장 위치를 찾아 원문 글자 위치(시작, 끝)를 돌려준다. 못 찾으면 None."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    flat = ''.join(text[i] for i in idx)
    s = nospace(sentence)
    p = flat.find(s)
    if p < 0 or not s: return None
    return idx[p], idx[p + len(s) - 1] + 1

def bigrams(s):
    t = nospace(s); return {t[i:i + 2] for i in range(len(t) - 1)}

def auto_anchors(answer, gold):
    """답변과 글자 겹침이 큰 줄을 골라 앵커로 삼는다(근사). 돌려주는 값: (앵커 목록, 답변 겹침 비율)."""
    A = bigrams(answer)
    if not A: return [], 0.0
    units = []
    for key in gold:
        t = pages.get(key, '')
        pos = 0
        for line in t.split('\n'):
            s = t.find(line, pos); pos = s + len(line)
            if len(nospace(line)) >= 8: units.append((key, s, s + len(line), bigrams(line)))
    covered, chosen = set(), []
    for _ in range(4):
        best = max(units, key=lambda u: len((u[3] & A) - covered), default=None)
        if not best or len((best[3] & A) - covered) < 0.05 * len(A): break
        covered |= best[3] & A; chosen.append((best[0], best[1], best[2]))
        if len(covered) >= 0.8 * len(A): break
    return chosen, len(covered) / len(A)

# ---------- 질문 세트 ----------
def load_sets():
    train, variants = [], {}
    for f in sorted(glob.glob(f'{ROOT}/korag_v3/data/reviews/train/train_review_v2/train_review_v2_0*.json')):
        train += [x for x in json.load(open(f, encoding='utf-8'))['items'] if x['status'] == '활성']
    for f in glob.glob(f'{ROOT}/korag_v3/data/candidates/train/variants_*_draft.json'):
        for x in json.load(open(f, encoding='utf-8'))['items']: variants[x['no']] = x
    sets = {'train_orig': [], 'train_varA': [], 'train_varB': [], 'dev': []}
    weak = 0
    for x in train:
        gold = [(x['doc'], p) for p in x['pages']]
        if any(g not in pages for g in gold): print('코퍼스에 없음', x['no']); continue
        anchors, cov = auto_anchors(x['new_answer'], gold)
        w = cov < 0.3 or not anchors; weak += w
        rec = dict(id=x['no'], gold=gold, anchors=anchors, weak=w)
        sets['train_orig'].append(dict(rec, q=x['new_question']))
        v = variants.get(x['no'])
        if v:
            sets['train_varA'].append(dict(rec, q=v['variant_a'])); sets['train_varB'].append(dict(rec, q=v['variant_b']))
    kf = {x['id']: x for x in json.load(open(f'{ROOT}/korag_v3/data/candidates/dev/dev_v3_keyfacts_draft.json', encoding='utf-8'))['items']}
    for ev in json.load(open(f'{ROOT}/korag_v3/data/candidates/dev/dev_v3_evidence_draft.json', encoding='utf-8'))['items']:
        gold = sorted({(e['doc'], e['page']) for e in ev['evidence']})
        anchors = []
        for e in ev['evidence']:
            r = find_range(pages.get((e['doc'], e['page']), ''), e['sentence'])
            if r: anchors.append(((e['doc'], e['page']), r[0], r[1]))
        w = False
        if len(anchors) < len(ev['evidence']):          # 근거 문장을 못 찾으면 자동 앵커로 대체
            anchors, cov = auto_anchors(kf[ev['id']]['answer'], gold); w = cov < 0.3 or not anchors
        sets['dev'].append(dict(id=ev['id'], q=ev['question'], gold=gold, anchors=anchors, weak=w))
    return sets, weak

# ---------- 한 설정 실행 ----------
def run_config(name, cfg, sets, ret_factory=None):
    t0 = time.time()
    docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in pages.items()]
    counter = ApproxCounter(0.95)
    chunks = chunk_documents(docs, cfg['chunk'], counter.count)
    cby = {c.chunk_id: c for c in chunks}
    ret = ret_factory() if ret_factory else BM25Retriever(index_title=True)
    ret.build(chunks)
    builder = ContextBuilder(counter, max_input_tokens=cfg['budget'], max_pages=cfg['max_pages'], reserve_tokens=RESERVE if cfg['budget'] == BUDGET else 0)
    t_build = time.time() - t0
    res = {}
    for sname, qs in sets.items():
        rows = []
        for q in qs:
            hits = ret.retrieve(q['q'], TOPK)
            ctx = builder.build(hits, cby, extra_tokens=counter.count(q['q']))
            used = defaultdict(list)
            for c in ctx.chunks: used[(c.source, c.page)].append((c.char_start, c.char_end))
            def covered(key, s, e):
                iv = sorted(used.get(key, [])); tot, cur = 0, s
                for a, b in iv:
                    a, b = max(a, cur), min(b, e)
                    if b > a: tot += b - a; cur = b
                return tot
            fr = [covered(k, s, e) / max(1, e - s) for k, s, e in q['anchors']]
            tot_len = sum(e - s for _, s, e in q['anchors']) or 1
            any_frac = sum(covered(k, s, e) for k, s, e in q['anchors']) / tot_len
            rank = None
            for h in hits:
                c = cby[h.chunk_id]
                if any(c.source == k[0] and c.page == k[1] and c.char_start < e and c.char_end > s for k, s, e in q['anchors']): rank = h.rank; break
            rows.append(dict(id=q['id'], weak=q['weak'], strict=bool(fr) and all(f >= 0.95 for f in fr), any=any_frac >= 0.5,
                             page_hit=any(g in used for g in q['gold']), rank=rank, n_units=len(ctx.chunks),
                             tokens=counter.count(ctx.text), truncated=ctx.truncated))
        res[sname] = rows
    json.dump(dict(name=name, config=cfg, n_chunks=len(chunks), seconds=round(time.time() - t0, 1), build_seconds=round(t_build, 1), results=res),
              open(OUT + f'chunk_exp_{name}.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'{name}: 청크 {len(chunks)}개, 인덱스 {t_build:.0f}초, 전체 {time.time() - t0:.0f}초', flush=True)

# ---------- 요약 ----------
def rate(rows, key, skip_weak=True):
    r = [x for x in rows if not (skip_weak and x['weak'])]
    return sum(bool(x[key]) for x in r) / max(1, len(r)), len(r)

def summarize():
    runs = {n: json.load(open(OUT + f'chunk_exp_{n}.json', encoding='utf-8')) for n in CONFIGS if os.path.exists(OUT + f'chunk_exp_{n}.json')}
    L = ['# v3 청크 실험 결과 (자동 생성)', '', '주 지표 strict = 정답 근거가 입력 안에 95% 이상 들어온 문항 비율(앵커가 약한 문항은 뺌). 계획: `korag_v3/docs/rag-experiment-plan.md`', '']
    L += ['| 설정 | 청크 수 | 원래(155) | 변형(310) | **평균(주)** | 개발 28 | 입력 청크 수 | 입력 토큰 | 원래 any | 원래 page_hit | 원래 MRR |', '|---|---|---|---|---|---|---|---|---|---|---|']
    score = {}
    for n, r in runs.items():
        R = r['results']
        so, _ = rate(R['train_orig'], 'strict'); sv, _ = rate(R['train_varA'] + R['train_varB'], 'strict'); sd, _ = rate(R['dev'], 'strict', False)
        ao, _ = rate(R['train_orig'], 'any'); po, _ = rate(R['train_orig'], 'page_hit')
        mrr = sum(1 / x['rank'] for x in R['train_orig'] if x['rank']) / len(R['train_orig'])
        nu = sum(x['n_units'] for x in R['train_orig']) / len(R['train_orig']); tk = sum(x['tokens'] for x in R['train_orig']) / len(R['train_orig'])
        score[n] = dict(avg=(so + sv) / 2, dev=sd, units=nu)
        L.append(f"| {n} | {r['n_chunks']} | {so:.1%} | {sv:.1%} | **{(so + sv) / 2:.1%}** | {sd:.1%} | {nu:.1f} | {tk:.0f} | {ao:.1%} | {po:.1%} | {mrr:.3f} |")
    cand = {n: s for n, s in score.items() if n != 'ref_service'}
    if cand:
        best = max(s['avg'] for s in cand.values())
        close = [n for n, s in cand.items() if best - s['avg'] <= 0.02]
        close.sort(key=lambda n: (cand[n]['units'], 'fixed' in n and not n.endswith('_0')))
        base = cand.get('whole', {}).get('dev')
        L += ['', '## 선택 규칙 적용(계획서 규칙 1~3)', f'- 1위 평균: {best:.1%}, 2%p 이내 후보: {", ".join(close)}']
        pick = None
        for n in close + [n for n in sorted(cand, key=lambda n: -cand[n]['avg']) if n not in close]:
            if base is None or cand[n]['dev'] >= base - 0.05: pick = n; break
            L.append(f'- {n}: 개발 {cand[n]["dev"]:.1%}가 기준선 {base:.1%}보다 5%p 넘게 나빠 건너뜀')
        L.append(f'- **선택: {pick}** (입력 청크 수가 적은 쪽, 같으면 겹침 없음 순)')
    L += ['', '## 약한 앵커 수(strict에서 제외된 문항)']
    if runs:
        R = next(iter(runs.values()))['results']
        L += [f'- {s}: {sum(x["weak"] for x in R[s])} / {len(R[s])}' for s in R]
    open(OUT + 'chunk_exp_summary.md', 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))

if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['summary']: summarize(); sys.exit()
    sets, weak = load_sets()
    print({k: len(v) for k, v in sets.items()}, '학습 원래 중 약한 앵커', weak, flush=True)
    for n in (args or list(CONFIGS)):
        run_config(n, CONFIGS[n], sets)
    summarize()
