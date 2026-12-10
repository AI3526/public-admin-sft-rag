"""v3 개발 28문항(dev_v3_keyfacts_draft.json)의 문장 단위 근거 후보를 만든다(읽기만 하고 새 파일에만 씀).
출력: korag_v3/data/candidates/dev/dev_v3_evidence_draft.json, korag_v3/data/reviews/dev/dev_v3_evidence_review.md
실행(프로젝트 폴더): uv run python -X utf8 -I korag_v3/scripts/dev/98_make_dev_v3_evidence.py
방법: 96_make_eval_evidence.py와 같다. 근거 쪽(evidence 목록 + 대체 쪽)의 문장 중 수치·핵심과 가장 겹치는 문장을 고른다.
"""
import json, re, collections, importlib.util, sys

spec = importlib.util.spec_from_file_location('ev96', 'korag_v3/scripts/common/96_make_eval_evidence.py')
src = open('korag_v3/scripts/common/96_make_eval_evidence.py', encoding='utf-8').read()
# 96의 함수만 재사용(모듈 실행 시 파일을 쓰지 않도록 함수 정의 부분만 실행)
ns = {}
exec(src.split('items = []')[0], ns)
pages, squash, split_sentences, num_tokens, best_sentences = ns['pages'], ns['squash'], ns['split_sentences'], ns['num_tokens'], ns['best_sentences']

dv = json.load(open('korag_v3/data/candidates/dev/dev_v3_keyfacts_draft.json', encoding='utf-8'))['items']
out = []
for it in dv:
    ev_pages = []
    for e in it['evidence']:
        if (e['doc'], e['page']) not in ev_pages:
            ev_pages.append((e['doc'], e['page']))
    alt_pages = [(it['doc'], p) for p in it['pages_alt']]
    nums = num_tokens(it['numeric_must']) or num_tokens(it['must'])
    sents = []
    for d, p in ev_pages + alt_pages:
        for s in split_sentences(pages[d].get(p, '')):
            sents.append((d, p, s))
    flat = [s for _, _, s in sents]
    chosen, covered = best_sentences(flat, it['must'], nums)
    where = {s: (d, p) for d, p, s in sents}
    unc = [n for n in nums if n not in covered]
    out.append({'id': it['id'], 'review_no': it['review_no'], 'question': it['question'], 'nums': nums,
                'evidence': [{'doc': where[s][0], 'page': where[s][1], 'sentence': s} for s in chosen], 'uncovered': unc})
json.dump({'n': len(out), 'items': out}, open('korag_v3/data/candidates/dev/dev_v3_evidence_draft.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
md = ['# v3 개발 28문항의 문장 단위 근거 후보', '', '- 자동 선택입니다. "수치 빠짐"은 그 수치가 근거 쪽 글자에 없다는 뜻(표 구조, 풀어쓴 연도, 계산값 등)입니다.', '']
bad = [o for o in out if o['uncovered'] or not o['evidence']]
md.append(f'- 수치가 빠졌거나 근거 문장을 못 찾은 문항: {len(bad)}개 ({", ".join(o["id"] for o in bad)})'); md.append('')
for o in out:
    md.append(f'### {o["id"]} (검수 {o["review_no"]}번) {o["question"]}')
    for e in o['evidence']:
        md.append(f'- 근거({e["page"]}쪽): {e["sentence"][:240]}')
    if o['uncovered']: md.append(f'- 수치 빠짐: {", ".join(o["uncovered"])}')
    md.append('')
open('korag_v3/data/reviews/dev/dev_v3_evidence_review.md', 'w', encoding='utf-8').write('\n'.join(md))
print('문항', len(out), '| 문제', len(bad), [o['id'] for o in bad])
