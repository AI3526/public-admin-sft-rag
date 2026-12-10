"""잠긴 개발·최종 문항(엣지 중 답이 있는 C·E 포함)의 문장 단위 근거 후보를 만든다.
잠긴 파일은 읽기만 하고 고치지 않는다. 결과(새 파일):
  korag_v3/data/candidates/common/eval_evidence_draft.json  (기계가 읽는 용)
  korag_v3/data/reviews/common/eval_evidence_review.md               (사람이 훑어보는 용)
실행(프로젝트 폴더): PYTHONIOENCODING=utf-8 uv run python korag_v3/scripts/common/96_make_eval_evidence.py
방법: 문항의 근거 쪽을 문장으로 쪼개고, key facts(핵심·수치)와 가장 겹치는 문장을 고른다. 수치가 쪽에 모두 있는지,
같은 수치가 문서의 다른 쪽에도 있는지(대체 근거 후보)를 표시한다. 최종 확정은 사람이 훑어보고 한다.
"""
import json, re, collections

L = 'korag/data/locked/'
CORPUS = 'korag/data/source/corpus_pages.jsonl'
pages = collections.defaultdict(dict)
for l in open(CORPUS, encoding='utf-8'):
    r = json.loads(l)
    pages[r['file']][r['page']] = r['text']


def squash(s):
    return re.sub(r'[\s,]', '', s or '')


def bigrams(s):
    s = re.sub(r'[^0-9A-Za-z가-힣]', '', s or '')
    return {s[i:i + 2] for i in range(len(s) - 1)}


def split_sentences(text):
    t = re.sub(r'\s+', ' ', text)
    parts = re.split(r'(?<=[다요음임함됨])\.\s+|\s+(?=[○□▪❍※◦•●■◆▶▷]\s?)|\s+-\s+(?=\S)', t)
    out = []
    for p in parts:
        p = p.strip(' ○□▪❍◦•●■◆▶▷-')
        if len(p) >= 8:
            out.append(p)
    return out


def num_tokens(strings):
    toks = []
    for s in strings:
        for m in re.findall(r'\d[\d,]*\.?\d*', s):
            m = m.replace(',', '').rstrip('.')
            if len(re.sub(r'\D', '', m)) >= 2:
                toks.append(m)
    return list(dict.fromkeys(toks))


def best_sentences(sents, must, nums):
    chosen, covered = [], set()
    # 수치를 덮는 문장을 먼저(탐욕적으로)
    left = list(nums)
    while left:
        best, bi = None, 0
        for s in sents:
            sq = squash(s)
            c = sum(1 for n in left if n in sq)
            if c > bi:
                best, bi = s, c
        if not best:
            break
        chosen.append(best)
        sq = squash(best)
        for n in list(left):
            if n in sq:
                covered.add(n)
                left.remove(n)
    # 핵심 문장과 겹치는 문장 하나 추가
    if not chosen or not nums:
        mb = set()
        for m in must:
            mb |= bigrams(m)
        scored = sorted(((len(bigrams(s) & mb) / (len(mb) or 1), s) for s in sents), reverse=True)
        for sc, s in scored[:2]:
            if sc > 0.15 and s not in chosen:
                chosen.append(s)
    return chosen, covered


items = []
srcs = [('dev', 'dev_locked', 'dev_keyfacts_locked'), ('final', 'final_eval_locked', 'final_keyfacts_locked')]
for split, qf, kf in srcs:
    q = {str(i['row_id']).split(':')[-1]: i for i in json.load(open(L + qf + '.json', encoding='utf-8'))['items']}
    for k in json.load(open(L + kf + '.json', encoding='utf-8'))['items']:
        it = q.get(str(k['id']))
        items.append(dict(split=split, id=str(k['id']), row_id=it['row_id'] if it else None, doc=k['doc'], page=k['page'], qtype=k.get('qtype'),
                          question=k['question'], must=k.get('must', []), numeric=k.get('numeric_must', []), kind='keyfacts'))
for split, ef in (('dev_edge', 'dev_edge_locked'), ('final_edge', 'final_edge_locked')):
    for it in json.load(open(L + ef + '.json', encoding='utf-8'))['items']:
        if it['expected_action'] == 'abstain':
            items.append(dict(split=split, id=it['row_id'], row_id=it['row_id'], doc=it['doc'], page=it['page'], qtype='엣지 ' + it['edge_type'],
                              question=it['question'], must=[it['expected']], numeric=[], kind='abstain'))
        else:
            items.append(dict(split=split, id=it['row_id'], row_id=it['row_id'], doc=it['doc'], page=it['page'], qtype='엣지 ' + it['edge_type'],
                              question=it['question'], must=[it['expected']], numeric=num_tokens([it['expected']]), kind='edge_answer'))

out = []
for it in items:
    if it['kind'] == 'abstain':
        out.append({**it, 'evidence': [], 'note': '답 없음(거절 기대): 근거 문장 없음. 함정이 되는 쪽만 표시', 'trap_page': it['page'], 'alt_pages': [], 'uncovered': []})
        continue
    p = pages[it['doc']].get(it['page'], '')
    sents = split_sentences(p)
    nums = num_tokens(it['numeric']) or num_tokens(it['must'])
    chosen, covered = best_sentences(sents, it['must'], nums)
    uncovered = [n for n in nums if n not in covered]
    alt = []
    if nums:
        for pg, tx in pages[it['doc']].items():
            if pg != it['page'] and all(n in squash(tx) for n in nums):
                alt.append(pg)
    out.append({**it, 'evidence': [{'doc': it['doc'], 'page': it['page'], 'sentence': s} for s in chosen],
                'note': '', 'uncovered': uncovered, 'alt_pages': sorted(alt), 'trap_page': None})

json.dump({'n': len(out), 'items': out}, open('korag_v3/data/candidates/common/eval_evidence_draft.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
md = ['# 개발·최종 문항의 문장 단위 근거 후보 (사람이 훑어보는 용)', '',
      '- 잠긴 문항은 고치지 않았고, 근거 문장은 새 파일에만 적었다. 근거 문장은 문항의 key facts와 가장 겹치는 문장을 자동으로 골랐다.',
      '- "수치 빠짐"이 있으면 그 수치가 근거 쪽에 글자로 안 나온 것이므로(표 구조, 풀어쓴 연도 등) 확인이 필요하다.',
      '- "대체 쪽"은 같은 수치가 모두 들어 있는 같은 문서의 다른 쪽이다(그 쪽의 문장도 정답으로 인정할지 정할 후보).', '']
cnt = collections.Counter()
for o in out:
    cnt[o['split']] += 1
md.append('- 문항 수: ' + ', '.join(f'{k} {v}' for k, v in cnt.items()))
bad = [o for o in out if o['kind'] != 'abstain' and (o['uncovered'] or not o['evidence'])]
md.append(f'- 근거 문장을 못 찾았거나 수치가 빠진 문항: {len(bad)}개 ({", ".join(o["id"] for o in bad)})')
md.append('')
cur = None
for o in out:
    if o['split'] != cur:
        cur = o['split']
        md += [f'## {cur}', '']
    md.append(f'### {o["id"]} · {o["qtype"]} · {o["doc"][:40]} {o["page"]}쪽')
    md.append(f'- 질문: {o["question"]}')
    if o['kind'] == 'abstain':
        md.append(f'- 답 없음(거절 기대): {o["must"][0]}')
        md.append('')
        continue
    if o['must']:
        md.append(f'- 핵심: {" / ".join(o["must"])[:240]}')
    for e in o['evidence']:
        md.append(f'- 근거 문장({e["page"]}쪽): {e["sentence"][:260]}')
    if not o['evidence']:
        md.append('- 근거 문장: (자동으로 못 찾음)')
    if o['uncovered']:
        md.append(f'- 수치 빠짐: {", ".join(o["uncovered"])}')
    if o['alt_pages']:
        md.append(f'- 대체 쪽 후보: {o["alt_pages"]}')
    md.append('')
open('korag_v3/data/reviews/common/eval_evidence_review.md', 'w', encoding='utf-8').write('\n'.join(md))
print('문항', len(out), cnt, '| 못 찾았거나 수치 빠짐', len(bad))
