"""검수 끝난 학습 문항(156 + 새 문항 7)을 문서 순으로 다시 검수하기 쉬운 md/json으로 만든다.
원본(train_audit_decisions.json, train_audit_v3_*.md, human_train_audit.md)은 읽기만 한다.
실행(프로젝트 폴더): PYTHONIOENCODING=utf-8 uv run python korag_v3/scripts/train/93_make_train_review.py sample|batches
결과: korag_v3/data/reviews/train/train_review_v2/
"""
import json, re, sys, os, collections

DEC = 'korag_v3/data/candidates/train/train_audit_decisions.json'
RET = 'korag_v3/data/candidates/train/train_retrieval_tags.json'
OUT = 'korag_v3/data/reviews/train/train_review_v2/'
SAMPLE = ['1-01', '1-11', '2-07', '2-13', '2-16', '3-07', '7-17', '8-07', '2-17', 'new-07']

d = json.load(open(DEC, encoding='utf-8'))
ret = json.load(open(RET, encoding='utf-8')) if os.path.exists(RET) else {}

fut = collections.defaultdict(list)
for c in d['retrieval_future_candidates']:
    fut[c['from']].append({'question': c['question'], 'answer': c['answer'], 'page': c['page'], 'note': c['note']})

MANUAL_OVERLAP = {
    '1-13': ['5-13과 같은 사실(기업구조조정리츠 취득세 중과 배제): 1-13은 요약, 5-13은 세부'],
    '5-13': ['1-13 요약 답에 같은 사실이 들어 있음'],
    '1-08': ['7-08 요약 답에 같은 사실(부채 중점관리기관 108개·감축대상 22개)이 들어 있음'],
    '7-08': ['1-08 세부 질문의 답이 요약에 들어 있음'],
    '2-09': ['같은 발표(220831) 별첨 문서가 개발 세트에 있음(개발 7099 등). 개발 7099는 교체 예정'],
    '4-03': ['같은 발표(220831) 별첨 문서가 개발 세트에 있음(개발 7099 등). 개발 7099는 교체 예정'],
    '1-06': ['같은 행사(2024 유엔 공공행정 포럼)를 다룬 최종 세트 문항 521·885·엣지 18과 사실이 겹칠 수 있음(참석 규모)'],
}
MANUAL_PENDING = {'8-07': '표 열 대응을 사용자가 PDF 쪽(인쇄 237쪽, 코퍼스 209쪽)에서 확인 대기',
                  '5-12': '복합 3곳 안(SFT)과 안 B(DPO 후보) 중 선택 대기, 답 토큰 수 확인 필요'}
TIME_GUIDE = {'2-16'}


def pl(s):
    return [int(x) for x in re.findall(r'\d+', str(s or ''))]


def doc_year(doc):
    m = re.match(r'^\D*?(\d{2})(\d{2})(\d{2})(?!\d)', doc)
    if m and 20 <= int(m.group(1)) <= 26 and 1 <= int(m.group(2)) <= 12:
        return f'20{m.group(1)}-{m.group(2)}-{m.group(3)}'
    m = re.search(r'(20\d{2})', doc)
    return m.group(1) if m else None


def features(q, pages, pg_note, ident):
    f = []
    if re.search(r'현재|최근|올해|그동안|전년|지난해|작년|이번|지금', q):
        f.append('상대적 표현')
    if ident in TIME_GUIDE:
        f.append('시점 안내형 답변')
    if re.search(r'표 해석|표 문항|표에서|표 값|표 주석|표 열|표 제목|표 문항으로', pg_note or ''):
        f.append('표 문항')
    if len(pages) > 1:
        f.append('여러 쪽 근거')
    return f


recs = []
for i in d['items']:
    ident = i['no']
    excluded = i['verdict'].startswith('제외')
    nq = i.get('question_new') or i['original_question']
    na = i.get('answer_new') or i['original_answer']
    ch = []
    if nq != i['original_question']:
        ch.append('질문')
    if na != i['original_answer']:
        ch.append('답변')
    pages = i.get('pages') or []
    if pages and sorted(set(pl(i['original_claimed']))) != sorted(set(pages)):
        ch.append('근거 쪽')
    prov = i.get('provenance')
    if prov in ('원본', '원본 수정', '직접 만듦'):
        origin = {'원본': '그대로', '원본 수정': '수정', '직접 만듦': '새로 만듦'}[prov]
        origin_basis = '기록됨'
    else:
        v = i['verdict']
        origin = '그대로' if v.startswith('유지') and not ch else ('새로 만듦' if v.startswith('교체') else '수정')
        origin_basis = '자동 분류(판정 단어 기준, 확인 필요)'
    if excluded:
        origin, origin_basis = '제외', '제외 판정'
    note = i.get('note', '')
    dpo_reason = ' / '.join(s.strip() for s in re.split(r'[.|]', note) if 'DPO' in s) or None
    recs.append(dict(
        no=ident, row_id=i['row_id'], doc=i['doc'], doc_year=doc_year(i['doc']), pages=pages, pages_alt=i.get('pages_alt') or [],
        pages_basis=i['pages_basis'], page_offset=i['offset'],
        new_question=nq, new_answer=na, original_question=i['original_question'], original_answer=i['original_answer'],
        status='제외' if excluded else '활성', origin=origin, origin_basis=origin_basis,
        change_reason=dict(verdict=i['verdict'], types=i['types'], note=note), changed_fields=ch,
        answerable='정답 있음',
        dpo_chosen=i.get('dpo_chosen'), dpo_chosen_pages=i.get('dpo_chosen_pages'), dpo_candidate=i.get('dpo_candidate'), dpo_reason=dpo_reason,
        retrieval=ret.get(ident), retrieval_status=i.get('retrieval_status'), natural_variants=fut.get(ident, []),
        question_features=features(nq, pages, note + ' ' + ' '.join(i['types']) + ' ' + i['verdict'], ident),
        overlap_flags=list(MANUAL_OVERLAP.get(ident, [])), pending=MANUAL_PENDING.get(ident),
        review=dict(decision=None, note=None)))
for n in d['new_items']:
    ident = n['id']
    rno = (n.get('replaces') or '').split('(')[0]
    rep = next((x for x in d['items'] if x['no'] == rno), None)
    recs.append(dict(
        no=ident, row_id=None, replaces=(dict(no=rno, row_id=rep['row_id'] if rep else None) if rno else None),
        doc=n['doc'], doc_year=doc_year(n['doc']), pages=n['pages'], pages_alt=n.get('pages_alt') or [],
        pages_basis='사용자가 쪽 원문에서 확인', page_offset='0',
        new_question=n['question'], new_answer=n['answer'], original_question=None, original_answer=None,
        status='활성', origin='새로 만듦', origin_basis='기록됨',
        change_reason=dict(verdict='새 문항', types=[], note=n.get('note', '')), changed_fields=['질문', '답변', '근거 쪽'],
        answerable='정답 있음', dpo_chosen=None, dpo_chosen_pages=None, dpo_candidate=None, dpo_reason=None,
        retrieval=ret.get(ident), retrieval_status=None, natural_variants=[],
        question_features=features(n['question'], n['pages'], '', ident),
        overlap_flags=list(MANUAL_OVERLAP.get(ident, [])), pending=None, review=dict(decision=None, note=None)))

# 같은 문서·같은 첫 근거 쪽에 2개 이상
grp = collections.defaultdict(list)
for r in recs:
    if r['status'] == '활성' and r['pages']:
        grp[(r['doc'], r['pages'][0])].append(r['no'])
for r in recs:
    if r['status'] == '활성' and r['pages']:
        o = [x for x in grp[(r['doc'], r['pages'][0])] if x != r['no']]
        if o:
            r['overlap_flags'].append(f'같은 문서·같은 쪽({r["pages"][0]}쪽)의 다른 문항: {", ".join(o)}')

# 문서 순 번호(제외 포함 163개)
recs.sort(key=lambda r: (r['doc'], (r['pages'] or [0])[0], r['no']))
for k, r in enumerate(recs, 1):
    r['new_no'] = k
cnt = collections.Counter(r['doc'] for r in recs if r['status'] == '활성')
for r in recs:
    r['doc_active_count'] = cnt.get(r['doc'], 0)

ORDER = ['new_no', 'no', 'row_id', 'replaces', 'doc', 'doc_year', 'doc_active_count', 'pages', 'pages_alt', 'pages_basis', 'page_offset',
         'new_question', 'new_answer', 'original_question', 'original_answer',
         'status', 'origin', 'origin_basis', 'changed_fields', 'change_reason', 'answerable',
         'dpo_chosen', 'dpo_chosen_pages', 'dpo_candidate', 'dpo_reason',
         'retrieval', 'retrieval_status', 'natural_variants', 'question_features', 'overlap_flags', 'pending', 'review']


def ordered(r):
    return {k: r.get(k) for k in ORDER}


def retr_line(r):
    t = r.get('retrieval')
    if r['status'] == '제외':
        return '(제외 문항이라 측정 안 함)'
    if not t:
        return '(아직 측정 안 함)'

    def fmt(b):
        return '입력에 들어감' if t.get(f'in_input_{b}') else '입력에 없음'
    rk = f'{t["gold_rank"]}위' if t.get('gold_rank') else '상위 5위 밖'
    s = f'정답 쪽 {rk} · 1,664토큰: {fmt(1664)} · 3,712토큰: {fmt(3712)} → {t["status"]}'
    if t.get('alt_rank'):
        s += f' (대체 쪽 {t["alt_rank"]}위)'
    return s


def md_item(r):
    L = []
    L.append(f'### new_no {r["new_no"]} · no {r["no"]} · ' + ('제외 문항' if r['status'] == '제외' else r['origin']))
    L.append(f'- row_id: {r["row_id"]}' + (f' (교체 대상: {r["replaces"]["no"]}, row_id {r["replaces"]["row_id"]})' if r.get('replaces') else ''))
    L.append(f'- 근거 쪽: {r["pages"]}' + (f' (대체: {r["pages_alt"]})' if r['pages_alt'] else '') + f' · 쪽 기준: {r["pages_basis"]}' + (f' · 보정값 {r["page_offset"]}' if r['page_offset'] not in ('0', 0, None) else ''))
    L.append(f'- **새 질문**: {r["new_question"]}')
    L.append(f'- **새 답변**: {r["new_answer"]}')
    if r['original_question'] is None:
        L.append('- 원래 질문/답변: (없음, 새로 만든 문항)')
    else:
        L.append('- 원래 질문: ' + ('(동일)' if r['original_question'] == r['new_question'] else r['original_question']))
        L.append('- 원래 답변: ' + ('(동일)' if r['original_answer'] == r['new_answer'] else r['original_answer']))
    cr = r['change_reason']
    L.append(f'- 변경 구분: {r["origin"]} · 구분 근거: {r["origin_basis"]} · 바뀐 곳: {", ".join(r["changed_fields"]) or "없음"}')
    L.append(f'- 판정: {cr["verdict"]}' + (f' · 유형: {", ".join(cr["types"])}' if cr['types'] else ''))
    if cr['note']:
        L.append(f'- 변경 이유(메모): {cr["note"]}')
    L.append(f'- 정답 유무: {r["answerable"]}')
    if r['dpo_chosen']:
        L.append(f'- DPO chosen: {r["dpo_chosen"]}' + (f' (근거 쪽 {r["dpo_chosen_pages"]})' if r['dpo_chosen_pages'] else ''))
    if r['dpo_candidate']:
        L.append(f'- DPO 후보: {json.dumps(r["dpo_candidate"], ensure_ascii=False)}')
    if r['dpo_reason']:
        L.append(f'- DPO 이유: {r["dpo_reason"]}')
    L.append(f'- 검색(현재 설정): {retr_line(r)}')
    if r['retrieval_status']:
        L.append(f'- 검색 표시: {r["retrieval_status"]}')
    for v in r['natural_variants']:
        L.append(f'- 자연스러운 변형 질문(검색 실패): {v["question"]} → {v["answer"]} ({v["page"]}쪽)')
    if r['question_features']:
        L.append(f'- 표시: {", ".join(r["question_features"])}')
    for o in r['overlap_flags']:
        L.append(f'- 겹침 확인: {o}')
    if r['pending']:
        L.append(f'- 확인 대기: {r["pending"]}')
    L.append('- 검수: [ ] 유지  [ ] 수정  [ ] 제외   메모: ')
    L.append('')
    return L


def write(name, rs, title):
    os.makedirs(OUT, exist_ok=True)
    json.dump({'title': title, 'n': len(rs), 'items': [ordered(r) for r in rs]}, open(OUT + name + '.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    L = [f'# {title}', '', f'- 문항 {len(rs)}개 · 문서 순(문서 이름, 근거 쪽, 기존 번호)', '- 굵은 글씨가 지금 확정본(새 질문, 새 답변), 원래 글은 그 아래', '']
    cur = None
    for r in rs:
        if r['doc'] != cur:
            cur = r['doc']
            L.append(f'## 문서: {cur}')
            L.append(f'발표일: {r["doc_year"] or "알 수 없음"} · 이 문서의 활성 문항 {r["doc_active_count"]}개')
            L.append('')
        L += md_item(r)
    open(OUT + name + '.md', 'w', encoding='utf-8').write('\n'.join(L))
    print(name, len(rs))


mode = sys.argv[1] if len(sys.argv) > 1 else 'sample'
if mode == 'sample':
    rs = [r for r in recs if r['no'] in SAMPLE]
    write('train_review_v2_sample', rs, '학습 문항 재검수 예시(10개)')
else:
    tot = len(recs)
    size = -(-tot // 8)
    batches, cur_b, last_doc = [], [], None
    for r in recs:
        if len(cur_b) >= size and r['doc'] != last_doc and len(batches) < 7:
            batches.append(cur_b)
            cur_b = []
        cur_b.append(r)
        last_doc = r['doc']
    batches.append(cur_b)
    for k, b in enumerate(batches, 1):
        write(f'train_review_v2_{k:02d}', b, f'학습 문항 재검수 {k}/8 (new_no {b[0]["new_no"]}~{b[-1]["new_no"]})')
