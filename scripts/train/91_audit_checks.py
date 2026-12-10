"""학습 문항 점검(156문항 + 새로 만든 문항) 끝난 뒤 자동 점검.
읽기만 한다(판정 기록·잠금 파일은 고치지 않음). 결과: korag_v3/data/reviews/train/train_audit_checks.md,
표시 초안: korag_v3/data/candidates/train/train_audit_provenance_draft.json
실행(프로젝트 폴더에서): PYTHONIOENCODING=utf-8 uv run python korag_v3/scripts/train/91_audit_checks.py
"""
import json, re, collections, itertools

DEC = 'korag_v3/data/candidates/train/train_audit_decisions.json'
CORPUS = 'korag/data/source/corpus_pages.jsonl'
LOCK = 'korag/data/locked/'
OUT_MD = 'korag_v3/data/reviews/train/train_audit_checks.md'
OUT_PROV = 'korag_v3/data/candidates/train/train_audit_provenance_draft.json'

d = json.load(open(DEC, encoding='utf-8'))
pages = {}
for l in open(CORPUS, encoding='utf-8'):
    r = json.loads(l)
    pages[(r['file'], r['page'])] = re.sub(r'[\s,]', '', r['text'])


def norm(s):
    return re.sub(r'\s+', '', s or '')


def bigrams(s):
    s = re.sub(r'[^0-9A-Za-z가-힣]', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jac(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if A and B else 0.0


# ---- 활성 문항 모으기 ----
recs = []
excluded = []
for it in d['items']:
    q = it.get('question_new') or it['original_question']
    a = it.get('answer_new') or it['original_answer']
    r = dict(id=it['no'], doc=it['doc'], q=q, a=a, pages=(it.get('pages') or []) + (it.get('pages_alt') or []),
             gold=it.get('pages') or [], verdict=it['verdict'], prov=it.get('provenance'),
             oq=it['original_question'], oa=it['original_answer'], kind='item')
    if it['verdict'].startswith('제외'):
        excluded.append(r)
    else:
        recs.append(r)
for n in d['new_items']:
    recs.append(dict(id=n['id'], doc=n['doc'], q=n['question'], a=n['answer'], pages=(n.get('pages') or []) + (n.get('pages_alt') or []),
                     gold=n.get('pages') or [], verdict='새 문항', prov='직접 만듦', oq='', oa='', kind='new'))

out = []
P = out.append
P('# 학습 문항 자동 점검 결과\n')
P(f'- 활성 문항 {len(recs)}개 (판정 기록 {len(d["items"])}개 중 제외 {len(excluded)}개를 빼고, 새로 만든 문항 {len(d["new_items"])}개를 더함)')
P(f'- 제외: {", ".join(r["id"] for r in excluded)}\n')

# ---- 1. 표시(원본/원본 수정/직접 만듦) ----
prov_draft = {}
amb = []
for r in recs:
    if r['prov'] in ('원본', '원본 수정', '직접 만듦'):
        prov_draft[r['id']] = (r['prov'], '기록됨')
        continue
    v = r['verdict']
    sim_a = jac(r['oa'], r['a']) if r['oa'] else 0
    sim_q = jac(r['oq'], r['q']) if r['oq'] else 0
    if r['kind'] == 'new':
        p, why = '직접 만듦', '새 문항'
    elif v.startswith('유지'):
        p, why = '원본', '유지'
    elif v.startswith('교체'):
        p, why = '직접 만듦', '교체'
        if sim_a >= 0.5:
            amb.append((r['id'], v, f'교체인데 답 겹침 {sim_a:.2f}(같은 사실이면 원본 수정)'))
    elif v.startswith('수정'):
        p, why = '원본 수정', '수정'
        if r['oa'] and sim_a < 0.2:
            amb.append((r['id'], v, f'수정인데 답 겹침 {sim_a:.2f}(다른 사실이면 직접 만듦)'))
    else:
        p, why = '원본 수정', '판정어 불명'
        amb.append((r['id'], v, '판정어를 해석 못 해 원본 수정으로 둠'))
    if p == '원본' and (r['q'] != r['oq'] or r['a'] != r['oa']):
        p, why = '원본 수정', '유지인데 질문·답변 글자가 다름'
        amb.append((r['id'], v, '유지인데 글자가 달라 원본 수정으로 둠'))
    prov_draft[r['id']] = (p, why)
cnt = collections.Counter(v[0] for v in prov_draft.values())
P('## 1. 표시 집계(초안)\n')
P(f'- 원본 {cnt["원본"]}개, 원본 수정 {cnt["원본 수정"]}개, 직접 만듦 {cnt["직접 만듦"]}개')
P(f'- 애매해서 사용자 확인이 필요한 {len(amb)}개:')
for a_ in amb:
    P(f'  - {a_[0]}: 판정 "{a_[1][:40]}" → {a_[2]}')
P('')
json.dump({k: {'provenance': v[0], 'basis': v[1]} for k, v in prov_draft.items()}, open(OUT_PROV, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ---- 2. 문서당 상한 ----
byd = collections.defaultdict(list)
for r in recs:
    byd[r['doc']].append(r['id'])
P('## 2. 문서당 문항 수(상한 3)\n')
over = {k: v for k, v in byd.items() if len(v) > 3}
P(f'- 문서 {len(byd)}개, 분포 {dict(sorted(collections.Counter(len(v) for v in byd.values()).items()))}')
P(f'- 상한 초과: {len(over)}개' + ('' if not over else ''))
for k, v in over.items():
    P(f'  - {k[:50]}: {v}')
P('')

# ---- 3. 학습 문항끼리 겹침 ----
P('## 3. 학습 문항끼리 비슷한 쌍 (질문 겹침 ≥0.45 또는 답변 겹침 ≥0.45, 같은 문서면 ≥0.35)\n')
pairs = []
for x, y in itertools.combinations(recs, 2):
    sq, sa = jac(x['q'], y['q']), jac(x['a'], y['a'])
    same = x['doc'] == y['doc']
    th = 0.35 if same else 0.45
    if sq >= th or sa >= th:
        pairs.append((max(sq, sa), x['id'], y['id'], sq, sa, same))
pairs.sort(reverse=True)
P(f'- {len(pairs)}쌍')
for m, i, j, sq, sa, same in pairs[:40]:
    P(f'  - {i} ↔ {j}: 질문 {sq:.2f}, 답변 {sa:.2f}' + (' (같은 문서)' if same else ''))
P('')

# 같은 문서 같은 쪽 문항(몰림)
P('## 3-2. 같은 문서·같은 쪽에 문항이 2개 이상 (참고)\n')
byp = collections.defaultdict(list)
for r in recs:
    for g in r['gold'][:1]:
        byp[(r['doc'], g)].append(r['id'])
for (doc, g), v in sorted(byp.items(), key=lambda x: -len(x[1])):
    if len(v) >= 2:
        P(f'  - {doc[:40]} {g}쪽: {v}')
P('')

# ---- 4. 학습 ↔ 개발·최종(엣지 포함) ----
ev = []
for f in ('dev_locked', 'final_eval_locked', 'dev_edge_locked', 'final_edge_locked'):
    x = json.load(open(LOCK + f + '.json', encoding='utf-8'))
    for it in x['items']:
        ev.append((f, it.get('row_id'), it['doc'], it['question']))
train_docs = {r['doc'] for r in recs}
ev_docs = {e[2] for e in ev}
P('## 4. 학습과 개발·최종(엣지 포함) 겹침\n')
P(f'- 같은 문서: {len(train_docs & ev_docs)}개 ' + (str(sorted(train_docs & ev_docs)) if train_docs & ev_docs else '(없음)'))
cl = []
for r in recs:
    for f, rid, doc, q in ev:
        s = jac(r['q'], q)
        if s >= 0.4:
            cl.append((s, r['id'], f, rid, q))
cl.sort(reverse=True)
P(f'- 질문이 비슷한 쌍(겹침 ≥0.4): {len(cl)}쌍')
for s, i, f, rid, q in cl[:20]:
    P(f'  - {i} ↔ {f}:{rid} {s:.2f} — {q[:60]}')
P('')

# ---- 5. 답변 숫자가 근거 쪽에 있는가 ----
P('## 5. 답변의 숫자가 근거 쪽(근거 쪽 + 대체 쪽) 글에 있는가\n')
miss = []
for r in recs:
    txt = ''.join(pages.get((r['doc'], p), '') for p in r['pages'])
    if not txt:
        miss.append((r['id'], '근거 쪽 글을 못 찾음', ''))
        continue
    bad = []
    for t in re.findall(r'\d[\d,]*\.?\d*', r['a']):
        t2 = t.replace(',', '').rstrip('.')
        if len(t2) < 2:
            continue
        if t2 not in txt:
            bad.append(t2)
    if bad:
        miss.append((r['id'], '답변 숫자가 쪽에 없음', ', '.join(bad)))
P(f'- 확인 필요 {len(miss)}개 (연도 풀어쓰기·합계·단위 환산이면 정상일 수 있음)')
for i, w, b in miss:
    P(f'  - {i}: {w} {b}')
P('')

# ---- 6. 질문에 연도 없음 ----
P('## 6. 질문에 연도·기준 시점이 없는 문항\n')
noyear = [r for r in recs if not re.search(r'\d{2,4}\s?년|\d{1,2}월|올해|지난해|상반기|하반기|분기', r['q'])]
P(f'- {len(noyear)}개 (질문이 문서 연도를 모르면 모호한 문항만 사용자가 판단)')
for r in noyear:
    P(f'  - {r["id"]}: {r["q"][:70]}')
P('')

# ---- 7. 옛 날짜 표기 ----
P('## 7. "7.15." 같은 점 표기 날짜가 남은 곳\n')
pat = re.compile(r'[’\'‘]?\d{2}\.\s?\d{1,2}\.\s?\d{0,2}|\d{1,2}\.\d{1,2}\.')
for r in recs:
    for lab, s in (('질문', r['q']), ('답변', r['a'])):
        m = pat.findall(s)
        if m:
            P(f'  - {r["id"]} {lab}: {m}')
P('')

# ---- 8. 의존·거절 후보 메모 ----
P('## 8. 참고\n')
P('- 검색 의존 문항(7-19, 7-20, 8-01, 8-16 등)은 v3 데이터 생성 때 정답 쪽이 입력에 들어갔는지 다시 확인한다(이 스크립트는 검색을 돌리지 않음).')
open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out)[:6000])
