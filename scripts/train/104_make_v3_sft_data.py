"""KoRAG v3 SFT 학습 데이터 만들기. 입력 형식은 D64·D65: 하이브리드(BM25+KURE-v1) 검색, 쪽 단위, 입력 예산 3,712토큰, 머리글 `[문서N] 파일명 (N쪽)`.
프롬프트는 v3(D66, rag.prompts v3). 검색 대상은 **학습 문서만**(개발·최종·평가 후보·제외 문서의 쪽은 학습 입력에 들어가지 않는다).
구성:
 1) 답함: train_review_v2의 활성 문항(review.decision이 '제외'면 뺌). 검색 결과에 정답 쪽이 다 안 들어오면 부족한 정답 쪽을 무작위 순위 자리에 끼워 넣는다(정답이 항상 입력에 있음).
    답 = `[답변]: <새 답변>` + `[출처]: 파일 N쪽; 파일 M쪽`
 2) 거절(검색 실패형): 같은 질문 중 일부를 골라 정답 쪽을 입력에서 뺀 입력으로 만든다. 답 = `[답변]: 지문에서 확인할 수 없습니다.` + `[출처]: 없음`. 입력의 다른 쪽에 답이 들어 있어 보이면(참고 답 글자쌍 60% 이상 겹침) 건너뜀.
 3) 거절 B형(연도·단계 함정): train_refusal_B_draft.json 중 status가 confirmed인 것(--draft면 전부). 함정 쪽을 입력에 반드시 넣는다.
실행(rag-pipeline 폴더에서):
  uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 --with tokenizers --with huggingface_hub python -X utf8 ../korag_v3/scripts/train/104_make_v3_sft_data.py [--final] [--draft]
기본은 확인용 초안(train_sft_v3_DRAFT.jsonl)을 만든다. --final이면 train_sft_v3.jsonl. 결과 요약: train_v3_data_summary.json"""
import sys, os, json, glob, random, csv, importlib.util
from collections import Counter
sys.path.insert(0, '.')
FINAL, DRAFT_B = '--final' in sys.argv, '--draft' in sys.argv
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D = load('../korag_v3/scripts/common/102_dense_experiment.py', 'exp102'); E = D.E
from rag.schema import Document
from rag.chunking import chunk_documents
from rag.context import ApproxCounter, ContextBuilder
from rag.prompts import get_prompt
from rag.retrievers.bm25 import BM25Retriever
from rag.retrievers.hybrid import HybridRetriever
from rag.adapters import build_adapter
from rag.text import get_tokenizer
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = '..'; V3 = f'{ROOT}/korag_v3'
SYSTEM = get_prompt('v3').system
BUDGET, RESERVE, MAX_OUT, TOTAL = 3712, 150, 384, 4096
N_REFUSAL_NATURAL, SEED = 27, 42
REFUSAL = '[답변]: 지문에서 확인할 수 없습니다.\n[출처]: 없음'
tok = Tokenizer.from_file(hf_hub_download('unsloth/Qwen3-14B-unsloth-bnb-4bit', 'tokenizer.json', revision='46105e245750aad3be7fd1d81c21cb03a0e438ed'))
ntok = lambda s: len(tok.encode(s).ids)
rng = random.Random(SEED)

# ---------- 검색 대상(학습 문서만) ----------
def docs_of(path, key=lambda x: x['doc']):
    if not os.path.exists(path): return set()
    d = json.load(open(path, encoding='utf-8')); its = d['items'] if isinstance(d, dict) and 'items' in d else d
    return {key(i) for i in its if isinstance(i, dict) and 'doc' in i}
alloc = json.load(open(f'{V3}/data/candidates/common/_allocation.json', encoding='utf-8'))
block = set(alloc['dev']) | set(alloc['final']) | set(alloc['excl'])
for p in glob.glob(f'{V3}/data/candidates/dev/*.json') + glob.glob(f'{V3}/data/candidates/final/*.json') + glob.glob(f'{V3}/data/candidates/common/select_*.json'):
    block |= docs_of(p)
for p in glob.glob(f'{ROOT}/korag/data/locked/*.json'): block |= docs_of(p)
for r in csv.DictReader(open(f'{ROOT}/korag/data/source/korag_excluded_train_docs.csv', encoding='utf-8-sig')): block.add(r['excluded_train_doc'])
adapter = build_adapter('korag_admin', {'project_root': ROOT, 'text_field': 'text'})
train_docs = {d.source for d in adapter.documents() if d.metadata.get('pool') == 'train'} - block
print(f'검색 대상: 학습 문서 {len(train_docs)}개 (제외한 평가·후보 문서 {len(block)}개)')

# ---------- 검색기: 전체 코퍼스 색인(임베딩 캐시 재사용) 후 학습 문서만 남김 ----------
docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in E.pages.items()]
counter = ApproxCounter(0.95)
chunks = chunk_documents(docs, {'strategy': 'whole'}, counter.count)
cby = {c.chunk_id: c for c in chunks}
retr = HybridRetriever([BM25Retriever(index_title=True), D.DenseRetriever('kure')], rrf_k=60, candidates=200)
retr.build(chunks)
allowed = {c.chunk_id for c in chunks if c.source in train_docs}
builder = ContextBuilder(counter, max_input_tokens=BUDGET, max_pages=99, reserve_tokens=RESERVE)
gram = get_tokenizer('char_ngram', (2, 2))

def cid(doc, page): return f'{doc}#{page}' if f'{doc}#{page}' in cby else next(c.chunk_id for c in chunks if c.source == doc and c.page == page)
def ranked(q, drop=()):
    hits = [h for h in retr.retrieve(q, 200) if h.chunk_id in allowed and h.chunk_id not in drop]
    return hits[:60]
def build(q, hits):
    return builder.build(hits, cby, extra_tokens=counter.count(SYSTEM) + counter.count(q) + 16)
def used_pages(ctx): return [(c.source, c.page) for c in ctx.chunks]
def ensure(q, hits, must):
    """must(쪽 목록)가 입력에 다 들어오게 한다. 빠진 쪽은 무작위 순위 자리에 끼워 넣는다."""
    ctx = build(q, hits)
    for _ in range(5):
        miss = [k for k in must if k not in used_pages(ctx)]
        if not miss: return ctx, hits
        n = max(1, len(ctx.chunks))
        for k in miss:
            h0 = next(h for h in retr.retrieve(k[0] + ' ' + q, 1)) if False else None
            hit = type(hits[0])(cid(*k), cby[cid(*k)].doc_id, 0.0, 0)
            hits = [h for h in hits if h.chunk_id != hit.chunk_id]
            hits.insert(rng.randrange(0, n), hit)
        ctx = build(q, hits)
    return ctx, hits
def overlap(answer, text):
    a = set(gram(answer)); return len(a & set(gram(text))) / max(1, len(a))
def fits(user, target): return ntok(SYSTEM) + ntok(user) + 40 <= TOTAL - MAX_OUT and ntok(target) <= MAX_OUT
def example(rid, kind, q, ctx, target, extra=None):
    user = f'지문:\n{ctx.text}\n\n질문:\n{q}'
    return dict(row_id=rid, kind=kind, **(extra or {}), messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}, {'role': 'assistant', 'content': target}]), user

# ---------- 학습 문항 읽기 ----------
items = []
for f in sorted(glob.glob(f'{V3}/data/reviews/train/train_review_v2/train_review_v2_0[1-8].json')):
    d = json.load(open(f, encoding='utf-8')); items += d['items'] if isinstance(d, dict) else d
act = [i for i in items if i['status'] == '활성' and (i.get('review') or {}).get('decision') not in ('제외',)]
# A 수정안(train_A_proposals.json): decision이 accept면 제안 질문·답변 반영, edit면 note를 새 답변으로 반영, reject·미결정은 그대로
pp = f'{V3}/data/candidates/train/train_A_proposals.json'
if os.path.exists(pp):
    prop = {x['no']: x for x in json.load(open(pp, encoding='utf-8'))['items']}; applied = Counter()
    for i in act:
        x = prop.get(i['no'])
        if not x or x.get('decision') not in ('accept', 'edit'): continue
        i = i  # 같은 객체를 직접 고침(입력 파일은 안 건드림)
        i['new_question'] = x['new_question']
        i['new_answer'] = x['note'] if x['decision'] == 'edit' and x.get('note') else x['new_answer']
        if x.get('new_doc'): i['doc'] = x['new_doc']; i['pages'] = x['new_pages']; i['pages_alt'] = []   # 근거 문서·쪽 변경(사용자 확정)
        applied[x['decision']] += 1
    print('A 수정안 반영:', dict(applied), '/ 미결정', sum(1 for x in prop.values() if not x.get('decision')))
assert all(i['doc'] in train_docs for i in act), '학습 문항의 문서가 검색 대상에 없음: ' + str([i['doc'] for i in act if i['doc'] not in train_docs])
print(f'답함 후보 {len(act)}개 (제외로 표시된 {sum(1 for i in items if i["status"]=="활성") - len(act)}개 뺌)')

out, stats, dropped, pos_gold = [], Counter(), [], []
def src_line(doc, pages): return '; '.join(f'{doc} {p}쪽' for p in pages)

for i in act:
    q, gold = i['new_question'].strip(), [(i['doc'], p) for p in i['pages']]
    ctx, hits = ensure(q, ranked(q), gold)
    if any(k not in used_pages(ctx) for k in gold): dropped.append(('gold_not_fit', i['new_no'])); stats['정답쪽 못 넣음(제외)'] += 1; continue
    target = f"[답변]: {i['new_answer'].strip()}\n[출처]: {src_line(i['doc'], i['pages'])}"
    ex, user = example(f"v3:{i['new_no']}", 'answerable', q, ctx, target, dict(src_no=i['no'], row=i['row_id']))
    if not fits(user, target): dropped.append(('too_long', i['new_no'])); stats['길이(제외)'] += 1; continue
    out.append(ex); stats['answerable'] += 1
    pos_gold.append(min(used_pages(ctx).index(k) + 1 for k in gold))

# 거절(검색 실패형): 한 쪽 근거·대체 쪽 없는 문항 중 무작위
_mx = json.load(open(f'{V3}/data/candidates/train/train_manual_exclude.json', encoding='utf-8')).get('refusal_exclude', []) if os.path.exists(f'{V3}/data/candidates/train/train_manual_exclude.json') else []
_no_ref = {r['new_no'] for r in _mx}   # 자연 거절 후보에서만 제외(답함으로는 사용)
cand = [i for i in act if len(i['pages']) == 1 and not i.get('pages_alt') and i['new_no'] not in _no_ref]
_fp = f'{V3}/data/candidates/train/train_refusal_natural_fixed.json'
if os.path.exists(_fp):   # 사용자가 확인한 고정 목록이 있으면 무작위 선택 대신 그대로 사용
    _fx = json.load(open(_fp, encoding='utf-8'))['new_nos']; cand = [i for i in act if i['new_no'] in _fx]
else: rng.shuffle(cand)
made = 0
for i in cand:
    if made >= N_REFUSAL_NATURAL and not os.path.exists(_fp): break
    q = i['new_question'].strip(); goldc = {cid(i['doc'], p) for p in i['pages']}
    ctx = build(q, ranked(q, drop=goldc))
    if overlap(i['new_answer'], ctx.text) >= 0.6: dropped.append(('ambiguous_refusal', i['new_no'])); continue
    ex, user = example(f"v3r:{i['new_no']}", 'refusal_natural', q, ctx, REFUSAL, dict(src_no=i['no']))
    if not fits(user, REFUSAL): continue
    out.append(ex); stats['refusal_natural'] += 1; made += 1

# 거절 B형
bp = f'{V3}/data/candidates/train/train_refusal_B_draft.json'
if os.path.exists(bp):
    for b in json.load(open(bp, encoding='utf-8'))['items']:
        if not (DRAFT_B or b.get('status') == 'confirmed'): stats['B형 미확정(건너뜀)'] += 1; continue
        assert b['doc'] in train_docs, f"B형 문서가 학습 문서가 아님: {b['doc']}"
        q, trap = b['question'].strip(), [(b['doc'], p) for p in b['trap_pages']]
        ctx, _ = ensure(q, ranked(q), trap)
        ex, user = example(f"v3b:{b['id']}", 'refusal_B', q, ctx, b.get('target') or REFUSAL)
        if not fits(user, ex['messages'][2]['content']): stats['B형 길이(제외)'] += 1; continue
        out.append(ex); stats['refusal_B'] += 1
else:
    print('train_refusal_B_draft.json 없음 → B형 없이 진행')

# 학습용 엣지 24개(v2에서 사용자 확정, 2026-12-02): 정해진 쪽을 입력에 반드시 넣고 하이브리드 검색 결과를 함께 줌. A·B는 거절, C는 답함, D는 부분 답.
ep = f'{ROOT}/korag/data/candidates/train_edge_selected.json'
eo = f'{V3}/data/candidates/train/train_edge_overrides.json'   # 사용자 확정 2026-12-09: 엣지 일부 제외·출처 시점 접두어(원본 train_edge_selected.json은 고치지 않음)
eov = json.load(open(eo, encoding='utf-8')) if os.path.exists(eo) else {'exclude': [], 'target_prefix': {}}
for it in json.load(open(ep, encoding='utf-8'))['items']:
    if it['id'] in eov['exclude']: stats['엣지 제외(사용자 확정)'] += 1; continue
    for a, b2 in eov.get('target_replace', {}).get(it['id'], []): it['target'] = it['target'].replace(a, b2)
    if it['id'] in eov['target_prefix']: it['target'] = it['target'].replace('[답변]: ', '[답변]: ' + eov['target_prefix'][it['id']], 1)
    if it['doc'] not in train_docs: stats['엣지 문서가 학습 대상 아님(제외)'] += 1; dropped.append(('edge_doc_blocked', it['id'])); continue
    q = it['question'].strip()
    ctx, _ = ensure(q, ranked(q), [(it['doc'], it['page'])])
    ex, user = example(f"v3e:{it['id']}", f"edge_{it['edge_type']}", q, ctx, it['target'], dict(origin='synthetic_edge_v2'))
    if not fits(user, it['target']): stats['엣지 길이(제외)'] += 1; continue
    out.append(ex); stats[f"edge_{it['edge_type']}"] += 1

# 코퍼스 점검(112)에서 입력에 답이 들어 있어 거절이 틀린 것으로 확인된 문항 제외(사용자 확정 2026-12-08)
xp = f'{V3}/data/candidates/train/train_corpus_check_exclude.json'
if os.path.exists(xp):
    xs = {x['row_id'] for x in json.load(open(xp, encoding='utf-8'))['exclude']}
    n0 = len(out); out = [r for r in out if r['row_id'] not in xs]
    print(f'점검 제외 {n0 - len(out)}개 (대상 {len(xs)}개)'); stats['점검 제외'] = n0 - len(out)

# A 문항 수동 제외(사용자 확정 2026-12-09): train_manual_exclude.json의 exclude[].row_ids
mp = f'{V3}/data/candidates/train/train_manual_exclude.json'
if os.path.exists(mp):
    ms = {r for x in json.load(open(mp, encoding='utf-8'))['exclude'] for r in x['row_ids']}
    n0 = len(out); out = [r for r in out if r['row_id'] not in ms]
    print(f'수동 제외 {n0 - len(out)}개 (대상 {len(ms)}개)'); stats['수동 제외'] = n0 - len(out)

rng.shuffle(out)
fn ='train_sft_v3.jsonl' if FINAL else 'train_sft_v3_DRAFT.jsonl'
os.makedirs(f'{V3}/data/results/train', exist_ok=True)
with open(f'{V3}/data/results/train/{fn}', 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
n = len(out); ref = sum(1 for r in out if r['kind'].startswith('refusal') or r['kind'] in ('edge_A', 'edge_B'))
lens = sorted(ntok(r['messages'][0]['content'] + r['messages'][1]['content']) for r in out)
summ = dict(file=fn, n=n, kinds=dict(stats), refusal=ref, refusal_rate=round(ref / n, 3), dropped=dropped,
            input_tokens=dict(median=lens[n // 2], p90=lens[int(n * .9)], max=lens[-1], limit=TOTAL - MAX_OUT),
            gold_position_in_input=dict(Counter(pos_gold)), retrieval_docs=len(train_docs), final=FINAL, draft_B=DRAFT_B)
json.dump(summ, open(f'{V3}/data/results/train/train_v3_data_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1))
