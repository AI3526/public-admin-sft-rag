# 기존 비교 문서(기본·SFT·SFT2·DPO2)에 DPO v3 답변을 더해 5모델 비교 문서를 만든다.
# 파인튜닝 4모델(SFT·SFT2·DPO v2·DPO v3) 답이 모두 같으면 "네 모델 공통" 한 번만 보여 준다.
import json, re
R = 'data/reviews/dev/'
C = 'data/results/dev/colab_out/'
def ld(f): return {r['row_id']: r for r in json.load(open(f, encoding='utf-8'))['results']}
for src, dst, suf, title in [
    ('dev_3models_view.md', 'dev_5models_view.md', 'dev', '개발 27문항'),
    ('edge_3models_view.md', 'edge_5models_view.md', 'dev_edge', '개발 엣지 58문항')]:
    sft = ld(f'{C}sft_v3/sft_{suf}.json'); s2 = ld(f'{C}sft2do_v3/sft2do_{suf}.json')
    d2 = ld(f'{C}dpo3_v3/dpo2_{suf}.json'); d3 = ld(f'{C}dpo3_v3/dpo3_{suf}.json')
    txt = open(R + src, encoding='utf-8').read()
    parts = re.split(r'(?m)^(?=### )', txt)
    head = parts[0]; out = []; same_ids = set(); q = {}
    for p in parts[1:]:
        i = re.match(r'### (\S+)', p).group(1)
        a = [m[i]['answer'].strip() for m in (sft, s2, d2, d3)]
        same4 = len(set(a)) == 1
        same3 = len(set(a[:3])) == 1
        p = p.rstrip()
        if p.endswith('---'): p = p[:-3].rstrip()
        # 본문: 기본 모델 블록까지만 남기고 파인튜닝 모델 블록은 다시 만든다
        k = p.index('- **기본 모델**'); k2 = p.index('\n- **', k + 5) if '\n- **' in p[k + 5:] else len(p)
        k2 = p.find('\n- **', k + 5)
        base = p[:k2].rstrip()
        def blk(n, x): return f"\n\n- **{n}**\n  > " + x.replace('\n', '\n  > ')
        if same4:
            base += blk('네 모델 공통(SFT·SFT 2에폭·DPO v2·DPO v3)', sft[i]['answer'])
        elif same3:
            base += blk('SFT·SFT 2에폭·DPO v2 공통', sft[i]['answer']) + blk('DPO v3', d3[i]['answer'])
        else:
            for n, m in [('SFT', sft), ('SFT 2에폭+드롭아웃', s2), ('DPO v2', d2), ('DPO v3', d3)]:
                base += blk(n, m[i]['answer'])
        base = re.sub(r'(### \S+ · .*?) · (세 답변 동일|답변이 다름)\s*\n',
                      lambda mm: mm.group(1) + (' · 네 답변 동일' if same4 else ' · 답변이 다름') + '\n', base, count=1)
        if same4: same_ids.add(i)
        out.append(base + "\n\n---\n\n")
    t = head + ''.join(out)
    t = t.rstrip()
    if t.endswith('---'): t = t[:-3].rstrip()
    t = re.sub(r'(?m)^\| (\S+) \| (.*?) \| (동일|다름) \|$',
               lambda m: f"| {m.group(1)} | {m.group(2)} | {'동일' if m.group(1) in same_ids else '다름'} |", t)
    t = t.replace('| id | 유형 | 세 답변 |', '| id | 유형 | 네 모델 답변 |')
    t = re.sub(r'(?m)^# .*$', f'# {title} — 기본 모델 + SFT·SFT2·DPO v2·DPO v3 답변 비교 (판정 전, 훑어보기용)', t, count=1)
    t = t.replace('**기본 모델 → SFT → SFT 2에폭+드롭아웃 → DPO v2**', '**기본 모델 → SFT → SFT 2에폭+드롭아웃 → DPO v2 → DPO v3**')
    t = re.sub(r'"세 답변 동일/다름"[^\n]*', '"네 답변 동일/다름"은 기본 모델을 뺀 네 모델(SFT·SFT 2에폭+드롭아웃·DPO v2·DPO v3)의 답이 글자까지 같은지만 기계로 비교한 것입니다.', t)
    t = re.sub(r'"세 답변 동일/다름"[^\n]*', '', t)
    open(R + dst, 'w', encoding='utf-8').write(t + '\n')
    print(dst, len(out), '네 모델 동일', len(same_ids))
