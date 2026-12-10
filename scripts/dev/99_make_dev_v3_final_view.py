"""개발 v3 확정본(간단 보기) 만들기: 개발 28 + 엣지 58 -> 한 문서.
읽는 파일: korag_v3/data/candidates/dev/dev_v3_keyfacts_draft.json, dev_v3_edge_draft.json
결과: korag_v3/data/reviews/dev/dev_v3_final_view.md (읽기용, 수정은 json에서)
실행(프로젝트 폴더): uv run python -X utf8 -I korag_v3/scripts/dev/99_make_dev_v3_final_view.py"""
import json, re
from collections import Counter
D='korag_v3/data/candidates/dev/'
kf=json.load(open(D+'dev_v3_keyfacts_draft.json',encoding='utf-8'))
ed=json.load(open(D+'dev_v3_edge_draft.json',encoding='utf-8'))
def short(doc): return re.sub(r'\.pdf$','',doc.strip())
def pages(p): return ', '.join(map(str,p)) if isinstance(p,list) else str(p)
T={'A':'A 거절(문서 전체에 답 없음)','B':'B 거절(연도·단계 함정)','C':'C 답함(비슷한 값과 구분)','D':'D 부분 답(있는 것만 답하고 없는 것은 밝힘)','E':'E 답함(과잉 거절 확인)'}
L=['# 개발 v3 확정본 (간단 보기)','',
 '개발 28문항 + 엣지 58문항. **읽기용 문서**이며 고칠 때는 json을 고친다(`korag_v3/data/candidates/dev/`). 아직 잠그지 않은 초안이다.','',
 f'- 개발 {len(kf["items"])}문항: `dev_v3_keyfacts_draft.json`',f'- 엣지 {len(ed["items"])}문항: `dev_v3_edge_draft.json`','']
ec=Counter(x['edge_type'] for x in ed['items'])
L+=['## 엣지 유형 개수','','| 유형 | 개수 |','|---|---|']+[f'| {T[k]} | {ec[k]} |' for k in 'ABCDE']+['']
dc=Counter(short(x['doc'].split(' & ')[0]) for x in ed['items'])
L+=['## 엣지 문서별 개수(첫 번째 문서 기준)','','| 문서 | 개수 |','|---|---|']+[f'| {k} | {v} |' for k,v in dc.most_common()]+['']
L+=['---','','# 1. 개발 28문항','']
for it in kf['items']:
    L+=[f'### {it["id"]}  ·  {it["qtype"]}  ·  {it["change"]}',f'- 문서: {short(it["doc"])} (쪽 {pages(it["page"])})',f'- 질문: {it["question"]}',f'- 정답: {it["answer"]}']
    if it.get('critical'): L.append('- 통과 조건(필수): '+' / '.join(it['critical']))
    if it.get('pitfalls'): L.append('- 함정: '+' / '.join(it['pitfalls']))
    L.append('')
L+=['---','','# 2. 엣지 58문항','']
for it in ed['items']:
    L+=[f'### {it["id"]}  ·  {T[it["edge_type"]]}  ·  {it.get("shape","")}',f'- 문서: {short(it["doc"])} (쪽 {pages(it["page"])})',f'- 질문: {it["question"]}']
    if it.get('answer'): L.append(f'- 정답: {it["answer"]}')
    L.append(f'- 기대 응답: {it["expected"]}')
    if it.get('pitfalls'): L.append('- 함정: '+' / '.join(it['pitfalls']))
    L.append('')
if ed.get('excluded'):
    L+=['---','','# 제외한 후보','']+[f'- {x["id"]}: {x["reason"]}' for x in ed['excluded']]+['']
open('korag_v3/data/reviews/dev/dev_v3_final_view.md','w',encoding='utf-8').write('\n'.join(L))
print('쓴 줄',len(L),'| 개발',len(kf['items']),'엣지',len(ed['items']))
