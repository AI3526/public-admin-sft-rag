# 5모델 비교 문서에 문항별 판정(엄격·느슨·완전·중대 오류·유형·메모)을 붙인 문서를 만든다.
# 판정 원본: data/results/dev/judgments/ (모델 이름을 가리고 섞어서 판정한 결과 + 되돌림 표)
import json, re, collections
R = 'data/reviews/dev/'; J = 'data/results/dev/judgments/'
ld = lambda f: json.load(open(f, encoding='utf-8'))
MAP = ld('data/results/dev/blind_mapping_SECRET.json')
M3 = ld(J + 'dpo3_mapping.json')
LAB = {'기본 모델': ['기본'], 'SFT': ['SFT'], 'SFT 2에폭+드롭아웃': ['SFT2'], 'DPO v2': ['DPO2'], 'DPO v3': ['DPO3'],
       'SFT·SFT 2에폭·DPO v2 공통': ['SFT', 'SFT2', 'DPO2'], '네 모델 공통(SFT·SFT 2에폭·DPO v2·DPO v3)': ['SFT', 'SFT2', 'DPO2', 'DPO3']}
SHOW = {'기본': '기본', 'SFT': 'SFT', 'SFT2': 'SFT 2에폭', 'DPO2': 'DPO v2', 'DPO3': 'DPO v3'}
def build(jf, mapkey, extra, src, dst):
    base = {it['id']: it for it in ld(J + jf)}
    mp = MAP[mapkey]
    j = {}  # id -> model -> answer judgment
    for i, it in base.items():
        j[i] = {}
        for L, a in it['answers'].items():
            for m in mp[i][L]: j[i][m] = a
        assert len(j[i]) == 4, i
    # DPO v3: 답이 DPO v2와 다른 문항은 따로 판정했고, 같은 문항은 DPO v2 판정을 그대로 쓴다
    for i in j: j[i]['DPO3'] = j[i]['DPO2']
    nsep = 0
    for f in extra:
        for it in ld(J + f):
            L = [k for k, v in M3[it['id']].items() if v == 'v3'][0]
            j[it['id']]['DPO3'] = it['answers'][L]; nsep += 1
    S = {m: collections.Counter() for m in SHOW}
    for i in j:
        for m, a in j[i].items():
            S[m]['엄격'] += a['pass_strict']; S[m]['느슨'] += a['pass_lenient']; S[m]['완전'] += a['full']
            S[m]['중대'] += a['severe']; S[m]['과잉거절'] += (a['err'] == '과잉거절')
    summ = ['| 모델 | 엄격 통과 | 느슨 통과 | 완전 | 중대 오류 | 과잉 거절 |', '|---|---|---|---|---|---|'] + \
           [f"| {SHOW[m]} | {S[m]['엄격']} | {S[m]['느슨']} | {S[m]['완전']} | {S[m]['중대']} | {S[m]['과잉거절']} |" for m in SHOW]
    txt = open(R + src, encoding='utf-8').read()
    parts = re.split(r'(?m)^(?=### )', txt)
    out = [parts[0].replace('(판정 전, 훑어보기용)', '(판정 포함)')]
    out[0] = out[0].replace('판정은 하지 않았습니다. ', '')
    out[0] = re.sub(r'(?m)^## 한눈에 보기', '## 판정 요약 (모델 이름을 가린 판정, 판정 흔들림 ±2문항)\n\n' + '\n'.join(summ) +
        '\n\n- 엄격/느슨 통과, 완전, 중대 오류, 과잉 거절의 뜻은 위 판정 기준(D68)과 같습니다.'
        '\n- 각 답변 밑의 `판정` 줄은 그 모델의 판정이고, 메모는 판정자가 적은 이유입니다. 정답과 필수 사실은 위 문항 설명에 있습니다.'
        '\n- DPO v3는 답이 DPO v2와 같은 문항에는 DPO v2의 판정을 그대로 썼고, 다른 문항 %d개는 따로 판정했습니다.\n\n## 한눈에 보기' % nsep, out[0], count=1)
    for p in parts[1:]:
        i = re.match(r'### (\S+)', p).group(1)
        blocks = re.split(r'(?m)^(?=- \*\*)', p)
        res = [blocks[0]]
        for b in blocks[1:]:
            lab = re.match(r'- \*\*(.*?)\*\*', b).group(1)
            if lab in LAB:
                b = b.rstrip('\n')
                if b.endswith('---'): b = b[:-3].rstrip()
                for m in LAB[lab]:
                    a = j[i][m]
                    f = lambda x: '○' if x else '×'
                    b += (f"\n  - **판정 [{SHOW[m]}]**: 엄격 {f(a['pass_strict'])} · 느슨 {f(a['pass_lenient'])} · 완전 {f(a['full'])}"
                          f" · 중대 오류 {f(a['severe'])} · 유형 {a['err']}" + (' · 날짜 오류' if a.get('date_error') else '') +
                          f" — {a['note']}")
                b += '\n\n'
            res.append(b)
        out.append(''.join(res))
    t = ''.join(out).rstrip()
    t = re.sub(r'(?m)\n---\s*$', '', t)
    open(R + dst, 'w', encoding='utf-8').write(t + '\n')
    print(dst, len(j), nsep); [print(' ', SHOW[m], dict(S[m])) for m in SHOW]
build('judge_dev_4models.json', 'dev_3models_view.md', ['judge_dpo3_dev.json'], 'dev_5models_view.md', 'dev_5models_judged.md')
build('judge_edge_4models.json', 'edge_3models_view.md', ['judge_dpo3_edge1.json', 'judge_dpo3_edge2.json'], 'edge_5models_view.md', 'edge_5models_judged.md')
