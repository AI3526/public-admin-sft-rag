"""표현 변형(variant_a/b)이 원래 질문보다 검색이 얼마나 어려워졌는지 잰다(현재 검색기 bm25_v1, 입력 3,712토큰).
rag-pipeline 폴더에서: uv run python ../korag_v3/scripts/train/97_check_variants.py
결과: korag_v3/data/candidates/train/variants_check.json
"""
import json, copy, glob, re
from rag.service import RagService
from rag.generators import FakeGenerator
R = '..'
cfg = json.load(open(f'{R}/experiments/configs/korag_admin/service/bm25_v1.json', encoding='utf-8'))
cfg['context']['max_input_tokens'] = 3712
svc = RagService.from_config(cfg, generator=FakeGenerator())
rev = {}
for f in glob.glob(f'{R}/korag_v3/data/reviews/train/train_review_v2/train_review_v2_0*.json'):
    for it in json.load(open(f, encoding='utf-8'))['items']:
        rev[it['new_no']] = it
var = []
for f in sorted(glob.glob(f'{R}/korag_v3/data/candidates/train/variants_*_draft.json')):
    var += json.load(open(f, encoding='utf-8'))['items']


def same(src, doc):
    a, b = src.replace('.pdf', ''), doc.replace('.pdf', '')
    return a == b or a.startswith(b[:25])


def bg(s):
    s = re.sub(r'[^0-9A-Za-z가-힣]', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jac(a, b):
    A, B = bg(a), bg(b)
    return len(A & B) / len(A | B) if A and B else 0


def test(q, it):
    out = svc.answer_sync(q)
    gold = it['pages']
    rank = next((k + 1 for k, x in enumerate(out.retrieved) if same(x['source'], it['doc']) and x['page'] in gold), None)
    inp = any(same(u['source'], it['doc']) and u['page'] in gold for u in out.used)
    return rank, inp


res = []
for v in var:
    it = rev[v['new_no']]
    row = {'new_no': v['new_no'], 'no': v['no']}
    for k, q in (('orig', it['new_question']), ('a', v['variant_a']), ('b', v['variant_b'])):
        rk, inp = test(q, it)
        row[k] = {'rank': rk, 'in_input': inp, 'sim_to_orig': round(jac(q, it['new_question']), 2)}
    res.append(row)
json.dump(res, open(f'{R}/korag_v3/data/candidates/train/variants_check.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
n = len(res)
for k in ('orig', 'a', 'b'):
    print(k, '입력 포함', sum(r[k]['in_input'] for r in res), '/', n, '| 5위 안', sum(1 for r in res if r[k]['rank']), '| 원래 질문과 글자 겹침 평균', round(sum(r[k]['sim_to_orig'] for r in res) / n, 2))
print('원래는 통과했는데 a에서 실패:', [r['new_no'] for r in res if r['orig']['in_input'] and not r['a']['in_input']][:40])
print('원래는 통과했는데 b에서 실패:', [r['new_no'] for r in res if r['orig']['in_input'] and not r['b']['in_input']][:40])
