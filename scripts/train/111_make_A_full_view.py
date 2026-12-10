"""학습 155문항 전체 보기: 문항마다 현재 질문·답변과 'A 판단'(수정 제안 / 유지+이유)을 나란히 보여 준다. 사용자가 제 판단과 다른 것만 표시하도록.
입력: train_review_v2 JSON, train_A_triage.json, train_A_proposals.json. 출력: korag_v3/data/reviews/train/train_A_full_view.md
사용(프로젝트 폴더에서): uv run python -X utf8 korag_v3/scripts/train/111_make_A_full_view.py"""
import json, glob, re
V3 = 'korag_v3'
items = []
for f in sorted(glob.glob(f'{V3}/data/reviews/train/train_review_v2/train_review_v2_0[1-8].json')):
    d = json.load(open(f, encoding='utf-8')); items += d['items'] if isinstance(d, dict) else d
act = sorted([i for i in items if i['status'] == '활성'], key=lambda i: i['new_no'])
tri = {r['no']: r for r in json.load(open(f'{V3}/data/candidates/train/train_A_triage.json', encoding='utf-8'))}
pr = json.load(open(f'{V3}/data/candidates/train/train_A_proposals.json', encoding='utf-8'))
prop = {x['no']: x for x in pr['items']}; nofix = pr['no_fix']
short = lambda d: re.sub(r'\.pdf$', '', d)[:44]
L = ['# 학습 155문항 전체 보기 (A 판단 포함)', '',
     '- 문항마다 현재 질문·답변과 **A 판단**을 나란히 적었다. 판단은 D62 ③(문서·연도를 밝히는 경우: 질문만으로 특정 안 됨 / 내용이 계획·전망·기준일에 묶임 / 여러 문서 합침)과 사용자 audit 원칙에 따른 것이다. 파일명은 답변에 쓰지 않는다(출처 줄이 따로 있음).',
     '- **제 판단과 다른 문항만** 오른쪽 칸에 표시해 주세요: `수정필요`(질문에 연도·기준 추가 / 답변에 시점·계획 명시), `유지`(제가 수정 제안한 것을 취소), 또는 메모.',
     '- 판단 기호: ✎ = 수정 제안 있음(수정안은 train_A_proposals.md), ○ = 유지(이유), △ = 자동 선별에서 걸렸으나 보고 유지로 정함.', '']
cnt = {'✎': 0, '△': 0, '○': 0}
cur = None
for i in act:
    no = i['no']
    if no in prop: sym, why = '✎', f"수정 제안: {prop[no]['kind']} — {prop[no]['reason']}"
    elif no in nofix: sym, why = '△', nofix[no]
    else:
        t = tri[no]
        sym, why = '○', t['why']
    cnt[sym] += 1
    if i['doc'] != cur:
        cur = i['doc']; L += [f"## {short(cur)}", '']
    L += [f"### [{sym}] new_no {i['new_no']} · no {no} · 쪽 {i['pages']}", f"- 질문: {i['new_question']}", f"- 답변: {i['new_answer']}", f"- **A 판단**: {why}", '- 내 판단과 다름(표시):   ', '']
L.insert(2, f"- 요약: ✎ {cnt['✎']}개 · △ {cnt['△']}개 · ○ {cnt['○']}개 (합계 {sum(cnt.values())})")
open(f'{V3}/data/reviews/train/train_A_full_view.md', 'w', encoding='utf-8').write('\n'.join(L))
print(cnt)
