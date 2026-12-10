"""학습 문항 A 선별: 어느 문항이 '문서·연도를 밝혀야 하는 내용'인지 가려낸다(D62·D66 기준). 수정안은 따로 만든다.
기준(사용자 확정 원칙: human_dev_audit.md 공통노트, human_dev_edge_audit_legit.md):
 - 질문에 연도·기간·기준·문서가 이미 특정돼 있으면 그 문서로만 답하면 됨(수정 불필요).
 - 질문만으로 문서·연도가 특정되지 않고, ① 같은 주제의 다른 연도·다른 문서가 코퍼스에 있거나(시리즈), ② 내용이 계획·전망·기준일에 묶여 있으면 → 고쳐야 함.
 - 주제가 하나뿐인 설명·정의·사건형은 그대로.
분류: S = 같은 주제의 다른 문서가 경쟁(질문에 연도 추가가 우선), P = 계획·전망·수치가 기준일에 묶임(답변에 문서·연도 표기), N = 수정 불필요.
실행(rag-pipeline 폴더에서): uv run python -X utf8 ../korag_v3/scripts/train/109_triage_A.py"""
import sys, json, glob, re, collections
sys.path.insert(0, '.')
from rag.schema import Document
from rag.chunking import chunk_documents
from rag.retrievers.bm25 import BM25Retriever
from rag.text import get_tokenizer
gram = get_tokenizer('char_ngram', (2, 2))
ROOT = '..'; V3 = f'{ROOT}/korag_v3'
pages = {}
for l in open(f'{ROOT}/korag/data/source/corpus_pages.jsonl', encoding='utf-8'):
    r = json.loads(l); pages[(r['file'], r['page'])] = r['text'] or ''
docs = [Document(doc_id=f'{f}#{p}', title=f[:-4] if f.lower().endswith('.pdf') else f, text=t, source=f, page=p) for (f, p), t in pages.items()]
chunks = chunk_documents(docs, {'strategy': 'whole'}); ret = BM25Retriever(index_title=True); ret.build(chunks)
cby = {c.chunk_id: c for c in chunks}
items = []
for f in sorted(glob.glob(f'{V3}/data/reviews/train/train_review_v2/train_review_v2_0[1-8].json')):
    d = json.load(open(f, encoding='utf-8')); items += d['items'] if isinstance(d, dict) else d
act = [i for i in items if i['status'] == '활성']
YEAR = re.compile(r"(19|20)\d\d\s*년|[’'‘]\s*\d\d|(?<!\d)\d{2}\s*년|\d{2}\s*\.\s*\d{1,2}|\d{1,2}\s*월|\d{2}\s*[~∼-]\s*\d{2}\s*년|올해|지난해|작년|내년")
CITE = re.compile(r"에 따르면|에 의하면|보도자료에서는|문서에서는")
BOUND = re.compile(r"전망|계획|목표|예정|추진|기준|현황|실적|건수|규모|비율|인원|예산|지정|평가|등급|%|조\s*원|억\s*원|명|개소|건")
rows = []
for i in act:
    q, a, doc = i['new_question'], i['new_answer'], i['doc']
    gold = [(doc, p) for p in i['pages']]
    hits = ret.retrieve(q, 20)
    gold_score = max([h.score for h in hits if (cby[h.chunk_id].source, cby[h.chunk_id].page) in gold] or [0])
    top = hits[0].score if hits else 0
    others = []
    for h in hits:
        c = cby[h.chunk_id]
        if c.source != doc and h.score >= 0.6 * max(gold_score, 1e-9) and c.source not in [o[0] for o in others]:
            ag = set(gram(a)); ov = len(ag & set(gram(c.text))) / max(1, len(ag))   # 경쟁 쪽이 답변 내용도 담고 있나(진짜 대안 근거인가)
            if ov >= 0.35: others.append((c.source, c.page, round(h.score / max(gold_score, 1e-9), 2), round(ov, 2)))
    qy, ac = bool(YEAR.search(q)), bool(CITE.search(a))
    nums = len(re.findall(r'\d', a))
    if qy: cls = 'N'; why = '질문에 연도·기준이 있음'
    elif others: cls = 'S'; why = f'다른 문서 {len(others)}개가 같은 질문에 경쟁(점수 비 {others[0][2]})'
    elif nums >= 3 and BOUND.search(a) and not ac: cls = 'P'; why = '수치·계획·현황이 시점에 묶였을 가능성(답변에 문서·연도 표기 없음)'
    else: cls = 'N'; why = '설명·정의·사건형이거나 수치가 적음'
    if ac and cls != 'N': cls = 'N'; why = '답변에 이미 문서 인용이 있음'
    rows.append(dict(new_no=i['new_no'], no=i['no'], doc=doc, pages=i['pages'], question=q, answer=a, cls=cls, why=why, competing=others[:3], q_has_year=qy, a_has_cite=ac))
json.dump(rows, open(f'{V3}/data/candidates/train/train_A_triage.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(collections.Counter(r['cls'] for r in rows))
for c in 'SP':
    print(c, [r['no'] for r in rows if r['cls'] == c])
