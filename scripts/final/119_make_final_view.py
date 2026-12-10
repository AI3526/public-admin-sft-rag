# 최종 61문항: 기본 vs SFT 답변과 판정을 문항별로 정리한 문서를 만든다.
import json, collections
D = 'data/results/final/'
L = lambda f: json.load(open(f, encoding='utf-8'))
locked = {i['final_no']: i for i in L('data/locked/final_v3_locked.json')['items']}
meta = {m['row_id']: m for m in L(D + 'final_v3_inputs_meta.json')['items']}
base = {r['row_id']: r for r in L(D + 'colab_out/base_final.json')['results']}
sft = {r['row_id']: r for r in L(D + 'colab_out/sft_final.json')['results']}
mp = L(D + 'judgments/final_blind_mapping.json')
J = {}
for n in range(1, 5):
    for it in L(D + f'judgments/judge_final_blind_{n}.json'):
        for Lt, a in it['answers'].items(): J.setdefault(it['id'], {})[mp[it['id']][Lt]] = a
        J[it['id']]['_b'] = (it['borderline'], it.get('borderline_reason', ''))
KIND = {'single': '한 문서 한 쪽', 'same_doc_far': '같은 문서 먼 쪽', 'cross_doc': '문서 간 비교', 'calc': '계산', 'edge': '엣지(거절·함정)'}
f = lambda x: '○' if x else '×'
def row(m):
    return None
def chg(i, key):
    b, s = J[i]['base'][key], J[i]['sft'][key]
    return '개선' if s and not b else '악화' if b and not s else '유지'
ids = sorted(J)
def cnt(sel, m):
    c = collections.Counter()
    for i in ids:
        if sel(i):
            a = J[i][m]; c['s'] += a['pass_strict']; c['l'] += a['pass_lenient']; c['f'] += a['full']; c['v'] += a['severe']; c['r'] += a['err'] == '과잉거절'
    return c
out = ['# 최종 61문항 — 기본 모델 vs SFT 3에폭 답변과 판정\n',
 '> 모델 이름을 가리고(A/B 무작위) 서브에이전트가 원문과 대조해 판정했습니다(D68 기준, 한 번 판정, 판정 흔들림 ±2문항). 두 모델 모두 같은 입력·프롬프트·생성 설정(greedy, 최대 384토큰)이고 호출 실패는 0건입니다.',
 '> **통과(엄격)**: 틀린 사실이 없고 질문이 물은 것을 얻음(연도·문서가 필요한 값은 본문에 밝힘). **통과(느슨)**: 판단이 갈릴 때 유리하게 본 것. **완전**: 필수 사실이 모두 있음. **중대 오류**: 틀린 값·지어냄(통과와 별개로 셈).',
 '> 정답과 필수 사실은 잠금 파일(`data/locked/final_v3_locked.json`) 그대로입니다. "입력에 정답 쪽 있음"이 아니오면 모델에 정답이 든 쪽이 전달되지 않은 문항(검색 놓침)입니다.\n',
 '## 요약 (전체 61문항, 호출 실패 기본 0 · SFT 0)\n',
 '| 구분 | 문항 | 모델 | 엄격 통과 | 느슨 통과 | 완전 | 중대 오류 | 과잉 거절 |', '|---|---|---|---|---|---|---|---|']
groups = [('전체', lambda i: True)] + [(KIND[k], (lambda i, k=k: meta[i]['kind'] == k)) for k in KIND] + \
         [('정답 쪽 입력에 있음', lambda i: meta[i]['gold_in_input']), ('정답 쪽 입력에 없음(검색 놓침)', lambda i: not meta[i]['gold_in_input'])]
for g, sel in groups:
    n = sum(1 for i in ids if sel(i))
    for m, nm in (('base', '기본'), ('sft', 'SFT')):
        c = cnt(sel, m); out.append(f"| {g} | {n} | {nm} | {c['s']} | {c['l']} | {c['f']} | {c['v']} | {c['r']} |")
out += ['', '## 문항별 변화 (엄격 통과 기준: 기본 → SFT)\n', '| 변화 | 문항 수 |', '|---|---|']
cs = collections.Counter(chg(i, 'pass_strict') for i in ids); cf = collections.Counter(chg(i, 'full') for i in ids)
out += [f"| 개선(기본 미통과 → SFT 통과) | {cs['개선']} |", f"| 유지 | {cs['유지']} |", f"| 악화(기본 통과 → SFT 미통과) | {cs['악화']} |", '',
        f"완전 기준: 개선 {cf['개선']}, 유지 {cf['유지']}, 악화 {cf['악화']}.", '',
        '| id | 종류 | 변화(엄격) |', '|---|---|---|'] + [f"| {i} | {KIND[meta[i]['kind']]} | {chg(i, 'pass_strict')} |" for i in ids]
for i in ids:
    it = locked[i]; ev = it['evidence']
    loc = ' / '.join(f"「{e['doc']}」 {e['page']}쪽" for e in ev)
    out += ['\n---\n', f"### {i} · {KIND[meta[i]['kind']]} · {chg(i, 'pass_strict')}(엄격) · 입력에 정답 쪽 {'있음' if meta[i]['gold_in_input'] else '없음'}",
            f"- **질문**: {it['question']}", f"- **원문 근거**: {loc}", f"- **정답**: {it['answer']}",
            '- **필수 사실**: ' + ' / '.join(f'({k + 1}) {m}' for k, m in enumerate(it['keyfacts'].get('must', [])))]
    for m, nm, R in (('base', '기본 모델', base), ('sft', 'SFT 3에폭', sft)):
        a = J[i][m]
        out += [f"\n- **{nm}**\n  > " + R[i]['answer'].replace('\n', '\n  > '),
                f"  - **판정**: 엄격 {f(a['pass_strict'])} · 느슨 {f(a['pass_lenient'])} · 완전 {f(a['full'])} · 중대 오류 {f(a['severe'])} · 유형 {a['err']}" + (' · 날짜 오류' if a.get('date_error') else '') + f" — {a['note']}"]
    if J[i]['_b'][0]: out.append(f"- **경계 문항**: {J[i]['_b'][1]}")
open('data/reviews/final/final_61_judged.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print(len(ids), dict(cs), dict(cf))
