"""새 문항 초안(JSON) 검사: 근거 인용이 쪽 본문에 글자 그대로 있는지, 답의 숫자가 근거에 있는지,
형식·중복·문서당 개수를 점검한다. 읽기만 한다(초안 파일을 고치지 않음).
실행(프로젝트 폴더):
  PYTHONIOENCODING=utf-8 uv run python korag_v3/scripts/common/95_verify_drafts.py korag_v3/data/candidates/dev/<파일>.json
초안 형식: {"set": "...", "items": [ {id, kind, question, evidence:[{doc,page,quote}], answer, ...}, ... ]}
"""
import json, re, sys, glob, collections

CORPUS = 'korag/data/source/corpus_pages.jsonl'
TRAIN_REVIEW = sorted(glob.glob('korag_v3/data/reviews/train/train_review_v2/train_review_v2_0*.json'))


def squash(s):
    return re.sub(r'[\s,]', '', s or '')


def bigrams(s):
    s = re.sub(r'[^0-9A-Za-z가-힣]', '', s or '')
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jac(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if A and B else 0.0


pages = {}
for l in open(CORPUS, encoding='utf-8'):
    r = json.loads(l)
    pages[(r['file'], r['page'])] = (squash(r['text']), squash(r.get('text_tables') or ''))

existing_q = []
for f in TRAIN_REVIEW:
    for it in json.load(open(f, encoding='utf-8'))['items']:
        existing_q.append(('학습 ' + it['no'], it['new_question']))
for f in ('dev_locked', 'dev_edge_locked', 'final_eval_locked', 'final_edge_locked'):
    for it in json.load(open(f'korag/data/locked/{f}.json', encoding='utf-8'))['items']:
        existing_q.append((f + ' ' + str(it['row_id']), it['question']))

path = sys.argv[1]
data = json.load(open(path, encoding='utf-8'))
items = data['items']
problems = []
KINDS = {'single', 'same_doc_far', 'cross_doc', 'calc', 'edge'}
ids = set()
for it in items:
    pid = it.get('id', '?')
    if pid in ids:
        problems.append((pid, '번호 중복'))
    ids.add(pid)
    for k in ('id', 'kind', 'question', 'evidence', 'answer'):
        if not it.get(k) and not (k == 'evidence' and it.get('kind') == 'edge'):
            problems.append((pid, f'필수 칸 없음: {k}'))
    if it.get('kind') not in KINDS:
        problems.append((pid, f'kind 값 이상: {it.get("kind")}'))
    ev = it.get('evidence') or []
    joined = ''
    for e in ev:
        key = (e.get('doc'), e.get('page'))
        if key not in pages:
            problems.append((pid, f'문서·쪽이 없음: {key}'))
            continue
        q = squash(e.get('quote'))
        if len(q) < 8:
            problems.append((pid, '인용이 너무 짧음'))
        elif q not in pages[key][0] and q not in pages[key][1]:
            problems.append((pid, f'인용이 쪽 본문에 글자 그대로 없음({e.get("page")}쪽): {e.get("quote")[:40]}'))
        joined += q
    if it.get('kind') in ('same_doc_far', 'cross_doc'):
        pgs = {(e['doc'], e['page']) for e in ev}
        docs = {e['doc'] for e in ev}
        if it['kind'] == 'same_doc_far':
            if len(docs) != 1 or len({p for _, p in pgs}) < 2:
                problems.append((pid, 'same_doc_far인데 한 문서의 서로 다른 두 쪽 이상이 아님'))
            else:
                ps = sorted({p for _, p in pgs})
                if ps[-1] - ps[0] < 2:
                    problems.append((pid, f'same_doc_far인데 쪽 간격이 2 미만: {ps}'))
        if it['kind'] == 'cross_doc' and len(docs) < 2:
            problems.append((pid, 'cross_doc인데 문서가 1개뿐'))
    if it.get('kind') != 'edge' and it.get('answer'):
        for t in re.findall(r'\d[\d,]*\.?\d*', it['answer']):
            t2 = t.replace(',', '').rstrip('.')
            if len(t2) >= 2 and t2 not in joined and not it.get('derived_numbers_ok'):
                problems.append((pid, f'답의 숫자 {t2}가 근거 인용에 없음(계산값이면 derived_numbers_ok와 계산식을 적을 것)'))
                break
    for lab, q in existing_q:
        if jac(it.get('question', ''), q) >= 0.6:
            problems.append((pid, f'기존 질문과 매우 비슷({lab}): {q[:40]}'))
            break
for a, b in [(x, y) for i, x in enumerate(items) for y in items[i + 1:]]:
    if jac(a['question'], b['question']) >= 0.6:
        problems.append((a['id'], f'{b["id"]}와 질문이 매우 비슷'))
per_doc = collections.Counter()
for it in items:
    if it.get('kind') == 'single' and it.get('evidence'):
        per_doc[it['evidence'][0]['doc']] += 1
big = {d: n for d, n in per_doc.items() if n > 3}
print(f'{path}: 문항 {len(items)}개, 종류 {dict(collections.Counter(i.get("kind") for i in items))}')
print(f'단일 문항이 문서당 3개를 넘는 문서: {big or "없음"}')
print(f'문제 {len(problems)}건')
for pid, m in problems:
    print(' -', pid, m)
