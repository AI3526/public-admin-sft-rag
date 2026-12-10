"""v3 최종 평가 61문항 잠금. 모델 답변을 보기 전에 한 번만 실행한다. 잠근 뒤에는 다시 실행하지 않는다.
기본은 점검만 한다(--execute를 붙여야 파일을 만들고 읽기 전용으로 바꾼다). 사용자가 잠금을 확정한 뒤에만 --execute.
입력: korag_v3/data/candidates/final/final_v3_selected_draft.json (excluded 표시 문항은 잠금 파일에 넣지 않고 제외 사유만 따로 기록),
      korag_v3/data/results/train/train_sft_v3.jsonl(학습 문서 확인), korag_v3/data/locked/dev_v3_*.json(개발 문서 확인),
      korag/data/source/corpus_pages.jsonl(쪽 본문), korag_v3/docs/selection-rules.md
출력: korag_v3/data/locked/final_v3_locked.json, LOCK_MANIFEST_FINAL_V3.json
사용(프로젝트 폴더에서): uv run python -X utf8 korag_v3/scripts/final/110_lock_final_v3.py [--execute]"""
import hashlib, json, os, re, stat, sys, collections
from datetime import date
EXEC = '--execute' in sys.argv
V3 = 'korag_v3'; LOCK = f'{V3}/data/locked'
raw = json.load(open(f'{V3}/data/candidates/final/final_v3_selected_draft.json', encoding='utf-8'))
allit = raw['items']
excluded = [x for x in allit if x.get('excluded')]
items = [x for x in allit if not x.get('excluded')]
sha = lambda b: hashlib.sha256(b).hexdigest()
norm = lambda s: re.sub(r'[\s’‘\'"“”`·ㆍ･‧]', '', s)
pg = {}
for l in open('korag/data/source/corpus_pages.jsonl', encoding='utf-8'):
    p = json.loads(l); pg[(p['file'], p['page'])] = p['text']
problems = []
if len(items) != 61: problems.append(f'사용 문항 {len(items)}개(61 아님)')
for k in ('id', 'final_no'):
    c = [v for v, n in collections.Counter(x[k] for x in items).items() if n > 1]
    if c: problems.append(f'{k} 중복 {c}')
edge = collections.Counter(x.get('edge_type') for x in items if x['kind'] == 'edge')
for t in 'ABCDE':
    if edge.get(t, 0) != 5: problems.append(f'엣지 {t}형 {edge.get(t, 0)}개(5 아님)')
for x in items:
    n = x['final_no']
    for k in ('id', 'kind', 'question', 'answer'):
        if not str(x.get(k, '')).strip(): problems.append(f'{n}: {k} 없음')
    if not (x.get('keyfacts') or {}).get('must'): problems.append(f'{n}: keyfacts.must 없음')
    if not x.get('evidence'): problems.append(f'{n}: evidence 없음'); continue
    for e in x['evidence']:
        key = (e['doc'], e['page'])
        if key not in pg: problems.append(f'{n}: 없는 쪽 {e["doc"][:30]} {e["page"]}'); continue
        if not e['quote'].strip(): problems.append(f'{n}: 빈 인용'); continue
        t = norm(pg[key])
        segs = [s for s in re.split(r'…|\.\.\.|\*', e['quote']) if len(norm(s)) >= 6]
        if any(norm(s) not in t for s in segs): problems.append(f'{n}: 인용이 쪽 본문에 없음')
# 학습·개발 문서와 겹침
tr = set()
for l in open(f'{V3}/data/results/train/train_sft_v3.jsonl', encoding='utf-8'):
    for m in re.finditer(r'\[문서\d+\]\s+(.+?\.pdf)\s+\(\d+쪽\)', json.loads(l)['messages'][1]['content']): tr.add(m.group(1).strip())
dv = set()
for f in ('dev_v3_locked.json', 'dev_v3_edge_locked.json'):
    for it in json.load(open(f'{LOCK}/{f}', encoding='utf-8'))['items']:
        if it.get('doc'): dv.add(it['doc'])
        for e in (it.get('evidence') if isinstance(it.get('evidence'), list) else []):
            if isinstance(e, dict) and e.get('doc'): dv.add(e['doc'])
fd = {e['doc'] for x in items for e in x['evidence']}
if fd & tr: problems.append(f'학습 문서와 겹침 {sorted(fd & tr)}')
if fd & dv: problems.append(f'개발 문서와 겹침 {sorted(fd & dv)}')
if not os.path.exists(f'{V3}/docs/selection-rules.md'): problems.append('selection-rules.md 없음')
print(f'최종 {len(items)}문항 (제외 보존 {len(excluded)}: {[x["id"] for x in excluded]}) / 문서 {len(fd)}개 / 학습 문서 {len(tr)} 개발 문서 {len(dv)}')
print('kind', dict(collections.Counter(x['kind'] for x in items)), '엣지', dict(sorted(edge.items())))
print('학습과 겹침', len(fd & tr), '개발과 겹침', len(fd & dv))
print('점검 문제', len(problems), problems[:20])
if not EXEC: print('점검만 했습니다(--execute 없음).'); sys.exit()
out_path = f'{LOCK}/final_v3_locked.json'; mp = f'{LOCK}/LOCK_MANIFEST_FINAL_V3.json'
if problems or os.path.exists(mp) or os.path.exists(out_path): sys.exit('잠금 중단: 문제가 있거나 이미 잠겨 있습니다.')
today = date.today().isoformat(); os.makedirs(LOCK, exist_ok=True)
out = {'status': f'LOCKED {today} - 사용자 확정. 수정 금지. 모델 답변 생성 전 잠금.', 'n': len(items), 'items': items,
       'excluded_preserved': [{'id': x['id'], 'final_no': x.get('final_no'), 'reason': x.get('excluded_reason'), 'question': x.get('question')} for x in excluded]}
json.dump(out, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
files = [out_path, f'{V3}/docs/selection-rules.md']
man = {'locked_on': today, 'files': {p: sha(open(p, 'rb').read()) for p in files}}
json.dump(man, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for p in files[:1] + [mp]: os.chmod(p, stat.S_IREAD)
print('잠금 완료', files)
