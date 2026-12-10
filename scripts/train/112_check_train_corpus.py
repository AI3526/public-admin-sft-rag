"""학습 문항 점검: 코퍼스 전체(평가 문서 포함)를 검색해서 다른 문서에도 답이 있는지 본다. 읽기 전용(학습 파일은 안 고침).
- 거절형(refusal_natural·refusal_B·edge_A·edge_B): (1) 학습 입력에 답이 들어 있어 보이는 쪽이 있는지(내 문서 포함), (2) 다른 문서에 질문 핵심어를 거의 다 가진 쪽이 있는지.
- 답함형(answerable·edge_C·edge_D): 다른 문서에 질문 핵심어를 거의 다 가진 쪽이 있는지(문서·연도에 따라 값이 달라질 수 있음).
핵심어: 질문의 한글·숫자 낱말(2자 이상, 흔한 말 제외). 쪽 본문에 (조사 떼고) 들어 있으면 덮은 것으로 센다.
출력: korag_v3/data/results/train/train_corpus_check.json, korag_v3/data/reviews/train/train_corpus_check.md
실행(rag-pipeline 폴더에서):
  uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 --with tokenizers --with huggingface_hub python -X utf8 ../korag_v3/scripts/train/112_check_train_corpus.py"""
import sys, os, json, re, importlib.util
sys.path.insert(0, '.')
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D = load('../korag_v3/scripts/common/102_dense_experiment.py', 'exp102'); E = D.E
from rag.schema import Document
from rag.chunking import chunk_documents
from rag.context import ApproxCounter
from rag.retrievers.bm25 import BM25Retriever
from rag.retrievers.hybrid import HybridRetriever
V3 = '../korag_v3'
rows = [json.loads(l) for l in open(f'{V3}/colab/upload/train_sft_v3_DRAFT.jsonl', encoding='utf-8')]
STOP = set('무엇 어떻게 어떤 얼마 몇 알려줘 알려 주세요 있나요 인가요 입니까 되나요 했나요 얼마나 무엇인가요 어디 누구 언제 위해 대한 대해 통해 따른 따라 관련 내용 경우 이후 이전 현재 구체적 구체적으로 방법 방안 계획 등 및 또는 그리고'.split())
def terms(q):
    out = []
    for w in re.findall(r'[0-9A-Za-z가-힣·\.]+', q):
        if len(w) < 2 or w in STOP: continue
        out.append(w)
    return out
def covered(w, text):
    if w in text: return True
    if len(w) >= 3 and w[:-1] in text: return True
    if len(w) >= 4 and w[:-2] in text: return True
    return False
def coverage(q, text):
    ts = terms(q)
    return (sum(covered(w, text) for w in ts) / len(ts) if ts else 0), ts
docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in E.pages.items()]
counter = ApproxCounter(0.95)
chunks = chunk_documents(docs, {'strategy': 'whole'}, counter.count); cby = {c.chunk_id: c for c in chunks}
retr = HybridRetriever([BM25Retriever(index_title=True), D.DenseRetriever('kure')], rrf_k=60, candidates=50); retr.build(chunks)
REF = ('refusal_natural', 'refusal_B', 'edge_A', 'edge_B')
res = []
for r in rows:
    u = r['messages'][1]['content']; q = u[u.rfind('질문:') + 3:].strip(); ctx = u[:u.rfind('질문:')]
    tgt = r['messages'][2]['content']; kind = r['kind']
    own = set(re.findall(r'([^;\n\[\]]+?\.pdf) \d+쪽', tgt))
    # 학습 입력의 쪽들(머리글 단위로 나눔)
    pages_in = re.split(r'(?=\[문서\d+\])', ctx)
    pages_in = [p for p in pages_in if p.startswith('[문서')]
    in_cov = []
    for p in pages_in:
        c, _ = coverage(q, p); head = p.split('\n', 1)[0]
        in_cov.append((round(c, 2), head))
    in_cov.sort(reverse=True)
    hits = retr.retrieve(q, 10); others = []
    for h in hits:
        ch = cby[h.chunk_id] if hasattr(h, 'chunk_id') else None
        if ch is None: continue
        c, ts = coverage(q, ch.text)
        others.append((round(c, 2), ch.source, ch.page))
    ts = terms(q)
    res.append(dict(row_id=r['row_id'], kind=kind, question=q, own=sorted(own), terms=ts,
                    in_input_top=in_cov[:2], corpus_top=sorted(others, reverse=True)[:4]))
json.dump(res, open(f'{V3}/data/results/train/train_corpus_check.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
flag = []
for x in res:
    ref = x['kind'] in REF
    if ref:
        # 학습 입력에 핵심어를 90% 이상 가진 쪽이 있거나, 코퍼스에 95% 이상 가진 쪽이 있으면 의심
        if x['in_input_top'] and x['in_input_top'][0][0] >= 0.9: flag.append((x, '입력에 핵심어 거의 다 있는 쪽 있음'))
        elif any(c >= 0.95 for c, _, _ in x['corpus_top']): flag.append((x, '코퍼스에 핵심어 거의 다 있는 쪽 있음'))
    else:
        oth = [(c, s, p) for c, s, p in x['corpus_top'] if s not in x['own'] and c >= 0.9]
        if oth: flag.append((x, '다른 문서에도 핵심어 거의 다 있음'))
L = [f'# 학습 문항 코퍼스 점검 (자동, 후보 추리기용)\n', f'총 {len(res)}개 중 걸린 것 {len(flag)}개. 걸렸다고 틀린 것은 아님(검색어 겹침 기준).\n']
for x, why in flag:
    L.append(f"## {x['row_id']} ({x['kind']}) — {why}\n- 질문: {x['question']}\n- 핵심어: {x['terms']}\n- 입력 안 상위: {x['in_input_top']}\n- 코퍼스 상위: {x['corpus_top']}\n- 이 문항의 문서: {x['own']}\n")
os.makedirs(f'{V3}/data/reviews/train', exist_ok=True)
open(f'{V3}/data/reviews/train/train_corpus_check.md', 'w', encoding='utf-8').write('\n'.join(L))
from collections import Counter
print('총', len(res), '걸린 것', len(flag), dict(Counter(x['kind'] for x, _ in flag)))
