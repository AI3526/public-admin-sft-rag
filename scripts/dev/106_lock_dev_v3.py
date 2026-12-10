"""v3 개발 문항(keyfacts)과 개발 엣지 58개 잠금. 모델 답변을 보기 전에 한 번만 실행한다. 잠근 뒤에는 다시 실행하지 않는다.
기본은 점검만 한다(--execute를 붙여야 파일을 만들고 읽기 전용으로 바꾼다). 사용자가 잠금을 확정한 뒤에만 --execute.
입력: korag_v3/data/candidates/dev/dev_v3_keyfacts_draft.json, dev_v3_edge_draft.json, korag_v3/docs/selection-rules.md
출력: korag_v3/data/locked/dev_v3_locked.json, dev_v3_edge_locked.json, LOCK_MANIFEST_DEV_V3.json
사용(프로젝트 폴더에서): uv run python -X utf8 korag_v3/scripts/dev/106_lock_dev_v3.py [--execute]"""
import hashlib, json, os, stat, sys, collections
from datetime import date
EXEC = '--execute' in sys.argv
V3 = 'korag_v3'; LOCK = f'{V3}/data/locked'
kf = json.load(open(f'{V3}/data/candidates/dev/dev_v3_keyfacts_draft.json', encoding='utf-8'))
eg = json.load(open(f'{V3}/data/candidates/dev/dev_v3_edge_draft.json', encoding='utf-8'))
sha = lambda b: hashlib.sha256(b).hexdigest()
problems = []
active = [i for i in kf['items'] if not i['eval_role'].startswith('예비')]
if len(kf['items']) != 28: problems.append(f"개발 keyfacts {len(kf['items'])}개(28 아님)")
for i in kf['items']:
    for k in ('id', 'doc', 'page', 'evidence', 'question', 'answer', 'must', 'critical', 'pitfalls'):
        if not i.get(k): problems.append(f"{i['id']}: {k} 없음")
if len(eg['items']) != 58: problems.append(f"엣지 {len(eg['items'])}개(58 아님)")
ids = [i['id'] for i in eg['items']] + [i['id'] for i in kf['items']]
if len(set(ids)) != len(ids): problems.append('id 중복')
for i in eg['items']:
    for k in ('id', 'edge_type', 'expected_action', 'doc', 'question', 'expected', 'pitfalls') + (('page',) if i['expected_action'] != 'abstain' else ()):
        if k not in i or i[k] in (None, '', []): problems.append(f"{i['id']}: {k} 없음")
    if i['expected_action'] != 'abstain' and not i.get('evidence'): problems.append(f"{i['id']}: 답함 문항에 evidence 없음")
if not os.path.exists(f'{V3}/docs/selection-rules.md'): problems.append('selection-rules.md 없음')
pend = kf.get('pending_confirm') or []
print(f"개발 keyfacts {len(kf['items'])}개(사용 {len(active)}, 예비 {len(kf['items']) - len(active)}) / 엣지 {len(eg['items'])}개",
      dict(collections.Counter((i['edge_type'], i['expected_action']) for i in eg['items'])))
print('keyfacts pending_confirm', len(pend), '건:', [p[:20] for p in pend])
print('점검 문제', len(problems), problems[:20])
if not EXEC: print('점검만 했습니다(--execute 없음).'); sys.exit()
if problems or os.path.exists(f'{LOCK}/LOCK_MANIFEST_DEV_V3.json'): sys.exit('잠금 중단: 문제가 있거나 이미 잠겨 있습니다.')
today = date.today().isoformat(); os.makedirs(LOCK, exist_ok=True)
out1 = {'status': f'LOCKED {today} - 사용자 확정. 수정 금지. 모델 답변 생성 전 잠금.', 'n': len(kf['items']), 'items': kf['items'], 'common_rules': kf.get('common_rules'), 'terms': kf.get('terms')}
out2 = {'status': f'LOCKED {today} - 사용자 확정. 수정 금지. 모델 답변 생성 전 잠금.', 'n': len(eg['items']), 'common_notes': eg.get('common_notes'), 'items': eg['items']}
files = []
for name, o in (('dev_v3_locked.json', out1), ('dev_v3_edge_locked.json', out2)):
    p = f'{LOCK}/{name}'; json.dump(o, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); files.append(p)
files.append(f'{V3}/docs/selection-rules.md')
man = {'locked_on': today, 'files': {p: sha(open(p, 'rb').read()) for p in files}}
mp = f'{LOCK}/LOCK_MANIFEST_DEV_V3.json'; json.dump(man, open(mp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for p in files + [mp]: os.chmod(p, stat.S_IREAD)
print('잠금 완료', files)
