"""학습 문항마다 현재 서비스 검색기(bm25_v1)로 정답 쪽 순위와 입력 포함 여부를 잰다. (읽기만 함)
실행: rag-pipeline 폴더에서  uv run python ../korag_v3/scripts/train/92_retrieval_tags.py [id 목록(쉼표)|all]
결과: korag_v3/data/candidates/train/train_retrieval_tags.json (id → 결과)
"""
import json, copy, sys, os
from rag.service import RagService
from rag.generators import FakeGenerator

ROOT = '..'
DEC = f'{ROOT}/korag_v3/data/candidates/train/train_audit_decisions.json'
OUT = f'{ROOT}/korag_v3/data/candidates/train/train_retrieval_tags.json'
cfg0 = json.load(open(f'{ROOT}/experiments/configs/korag_admin/service/bm25_v1.json', encoding='utf-8'))
d = json.load(open(DEC, encoding='utf-8'))
recs = []
for i in d['items']:
    if i['verdict'].startswith('제외'):
        continue
    recs.append(dict(id=i['no'], doc=i['doc'], q=i.get('question_new') or i['original_question'],
                     pages=i.get('pages') or [], alt=i.get('pages_alt') or []))
for n in d['new_items']:
    recs.append(dict(id=n['id'], doc=n['doc'], q=n['question'], pages=n.get('pages') or [], alt=n.get('pages_alt') or []))
want = sys.argv[1] if len(sys.argv) > 1 else 'all'
if want != 'all':
    ids = set(want.split(','))
    recs = [r for r in recs if r['id'] in ids]
res = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}


def same(src, doc):
    a, b = src.replace('.pdf', ''), doc.replace('.pdf', '')
    return a == b or a.startswith(b[:25])


for budget in (1664, 3712):
    cfg = copy.deepcopy(cfg0)
    cfg['context']['max_input_tokens'] = budget
    svc = RagService.from_config(cfg, generator=FakeGenerator())
    for r in recs:
        out = svc.answer_sync(r['q'])
        ranks = [(k + 1) for k, x in enumerate(out.retrieved) if same(x['source'], r['doc']) and x['page'] in r['pages']]
        ranks_alt = [(k + 1) for k, x in enumerate(out.retrieved) if same(x['source'], r['doc']) and x['page'] in r['alt']]
        used = [(u['source'][:14], u['page']) for u in out.used]
        in_in = any(same(u['source'], r['doc']) and u['page'] in r['pages'] for u in out.used)
        in_alt = any(same(u['source'], r['doc']) and u['page'] in r['alt'] for u in out.used)
        e = res.setdefault(r['id'], {})
        e['gold_rank'] = ranks[0] if ranks else None            # 상위 5위 안 정답 쪽 순위(없으면 None)
        e['alt_rank'] = ranks_alt[0] if ranks_alt else None
        e[f'in_input_{budget}'] = in_in
        e[f'alt_in_input_{budget}'] = in_alt
        e[f'used_pages_{budget}'] = used
    print('budget', budget, 'done', len(recs), flush=True)
for r in recs:
    e = res[r['id']]
    e['status'] = ('통과(1,664·3,712)' if e['in_input_1664'] else ('3,712에서만 통과' if e['in_input_3712'] else '실패'))
json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
