"""DPO 3차(v2 어댑터 위에서 이어서) 선호쌍 초안. 학습 문서에서 나온 SFT 학습 문항(train_sft_v3.jsonl)만 쓴다. 개발·엣지·최종 문항은 쓰지 않는다.
유형: 모순형(정답을 쓰고도 확인 불가로 시작) 20, 과잉 거절 R1(짧은 정답 대 순수 거절) 17, 부분 답 형식 12(6문항 x 2), 거절 유지 안전장치 R4 15(기존 쌍에서).
출력: korag_v3/data/results/train/dpo_pairs_v3c_DRAFT.json / korag_v3/colab/upload/dpo_pairs_v3c.jsonl (사용자 확인 전)
실행(프로젝트 폴더): uv run python -X utf8 korag_v3/scripts/train/111_make_dpo_pairs_v3c.py"""
import json, random, collections
rng = random.Random(20261210)
R = [json.loads(l) for l in open('korag_v3/data/results/train/train_sft_v3.jsonl', encoding='utf-8')]
OLD = [json.loads(l) for l in open('korag_v3/colab/upload/dpo_pairs_v3b.jsonl', encoding='utf-8')]
PURE = '[답변]: 지문에서 확인할 수 없습니다.\n[출처]: 없음'
old_users = collections.defaultdict(list)
for p in OLD: old_users[p['prompt'][1]['content']].append(p['type'][:2])
ans = [r for r in R if r['kind'] == 'answerable' and r['messages'][2]['content'] != PURE and '확인할 수 없' not in r['messages'][2]['content']]
def body(a): return a.split('\n[출처]')[0].replace('[답변]: ', '', 1)
def src(a): return '\n[출처]' + a.split('\n[출처]', 1)[1]
def mk(typ, r, rej, n):
    m = r['messages']; return {'type': typ, 'prompt': m[:2], 'chosen': m[2]['content'], 'rejected': rej, 'src': r['row_id']}
pairs = []
# 1) 모순형 20: 답 길이 260자 이하, 무작위
cand = [r for r in ans if len(r['messages'][2]['content']) <= 260]; rng.shuffle(cand)
used = set()
for r in cand[:20]:
    a = r['messages'][2]['content']; used.add(r['row_id'])
    pairs.append(mk('C1 정답을 쓰고도 확인할 수 없다고 시작함', r, '[답변]: 지문에서 확인할 수 없습니다. ' + body(a) + src(a), 0))
# 2) R1 17: 짧은 답(120자 이하), 기존 R1·모순형에 안 쓴 것
old_r1 = {u for u, t in old_users.items() if 'R1' in t}
cand = [r for r in ans if r['row_id'] not in used and r['messages'][1]['content'] not in old_r1 and len(r['messages'][2]['content']) <= 200]; rng.shuffle(cand)
for r in cand[:17]:
    pairs.append(mk('R1 답이 있는데 거절함(짧은 답)', r, PURE, 0))
# 3) 부분 답 형식 6문항 x 2
D = {  # row_id: (끊는 문장 앞부분 자르는 표식, 거절 먼저형 rejected 본문)
 'v3e:train-edge-11': ('다만 ', '지문에서 확인할 수 없습니다. 경상경비 3%, 업무추진비 10% 삭감률만 나와 있고 절감되는 예산액은 없습니다.'),
 'v3e:train-edge-12': ('다만 ', '지문에서 확인할 수 없습니다. 보험료 지원 비율(55%~100%)만 나와 있고 총 가입 건수는 없습니다.'),
 'v3e:train-edge-14': ('다만 ', '지문에서 확인할 수 없습니다. 교량 폭 확장(5.0m에서 6.0m)만 나와 있고 확장 공사의 완료 시기는 없습니다.'),
 'v3e:train-edge-18': ('다만 ', '지문에서 확인할 수 없습니다. 신설 기능(모바일 앱, 예약알림, 이용만족도 표시)만 나와 있고 시스템 구축 비용은 없습니다.'),
 'v3e:train-edge-22': ('다만 ', '지문에서 확인할 수 없습니다. 바이러스·세균 99.9% 제거만 나와 있고 판매 대수는 없습니다.'),
 'v3:30': (' 그 이후의 ', '지문에서 확인할 수 없습니다. 국제학교 4개와 2022년 4월 재학생 4,543명만 나와 있고 최신 재학생 수는 없습니다.')}
by = {r['row_id']: r for r in R}
for rid, (mark, refuse_first) in D.items():
    r = by[rid]; a = r['messages'][2]['content']; b = body(a); s = src(a)
    head = b.split(mark)[0].rstrip()
    pairs.append(mk('P1 부분 답: 없는 것을 짚지 않고 끊어서 씀', r, '[답변]: ' + head + ' 지문에서 확인할 수 없습니다.' + s, 0))
    pairs.append(mk('P2 부분 답: 답이 있는 부분을 두고 거절로 시작함', r, '[답변]: ' + refuse_first + '\n[출처]: 없음', 0))
# 4) R4 안전장치 15: 기존 R4 쌍
r4 = [p for p in OLD if p['type'].startswith('R4')]; rng.shuffle(r4)
for p in r4[:15]:
    pairs.append({'type': 'R4 정당한 거절 대신 지어냄(안전장치)', 'prompt': p['prompt'], 'chosen': p['chosen'], 'rejected': p['rejected'], 'src': p['pair_id']})
for k, p in enumerate(pairs, 1): p['pair_id'] = f'dpo3-{k:03d}'
tot = collections.Counter(p['type'][:2] for p in pairs); print(len(pairs), dict(tot))
for t in sorted(tot):
    L = [(len(p['chosen']), len(p['rejected'])) for p in pairs if p['type'][:2] == t]
    print(t, 'chosen평균', round(sum(a for a, _ in L) / len(L)), 'rejected평균', round(sum(b for _, b in L) / len(L)))
json.dump(pairs, open('korag_v3/data/results/train/dpo_pairs_v3c_DRAFT.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
with open('korag_v3/colab/upload/dpo_pairs_v3c.jsonl', 'w', encoding='utf-8') as f:
    for p in pairs: f.write(json.dumps({k: p[k] for k in ('pair_id', 'type', 'prompt', 'chosen', 'rejected')}, ensure_ascii=False) + '\n')
# 사람이 읽는 파일
out = ['# DPO 3차 선호쌍 초안 (v2 어댑터 위에서 이어서) — 사용자 확인용\n', f'총 {len(pairs)}쌍: ' + ', '.join(f'{k} {v}' for k, v in sorted(tot.items())) + '\n',
       '- 질문 지문은 생략하고 **질문, chosen(선호), rejected(비선호)**만 보여 줍니다. 학습 문서에서 나온 학습 문항만 썼습니다.\n']
for p in pairs:
    q = p['prompt'][1]['content'].split('질문:')[-1].strip()
    out.append(f"\n---\n\n### {p['pair_id']} · {p['type']} · 원본 {p['src']}\n- **질문**: {q}\n- **chosen**: {p['chosen'].replace(chr(10), ' ‖ ')}\n- **rejected**: {p['rejected'].replace(chr(10), ' ‖ ')}\n")
open('korag_v3/data/reviews/train/dpo_pairs_v3c_view.md', 'w', encoding='utf-8').write(''.join(out))
