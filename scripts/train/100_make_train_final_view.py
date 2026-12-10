"""학습 v3 확정본(간단 보기) 만들기: 활성 155문항 -> 한 문서.
읽는 파일: korag_v3/data/reviews/train/train_review_v2/train_review_v2_0*.json (스크립트 93이 만든 정리본)
결과: korag_v3/data/reviews/train/train_v3_final_view.md (읽기용, 고칠 때는 train_audit_decisions.json을 고치고 93번을 다시 실행)
실행(프로젝트 폴더): uv run python -X utf8 -I korag_v3/scripts/train/100_make_train_final_view.py"""
import json, glob, re
from collections import Counter
items=[]
for f in sorted(glob.glob('korag_v3/data/reviews/train/train_review_v2/train_review_v2_0*.json')):
    items+=json.load(open(f,encoding='utf-8'))['items']
act=sorted([x for x in items if x['status']=='활성'],key=lambda x:x['new_no'])
exc=[x for x in items if x['status']!='활성']
def short(d): return re.sub(r'\.pdf$','',d.strip())
def pg(x):
    s=', '.join(map(str,x['pages']))
    return s+(f' (대체 {", ".join(map(str,x["pages_alt"]))})' if x.get('pages_alt') else '')
def reason(x):
    r=x.get('change_reason')
    if isinstance(r,dict):
        return (r.get('verdict') or '제외')+' — '+', '.join(r.get('types') or [])
    return str(r or '제외')
oc=Counter(x['origin'] for x in act); dc=Counter(short(x['doc']) for x in act)
L=['# 학습 v3 확정본 (간단 보기)','',
 '활성 학습 문항. **읽기용 문서**이다. 고칠 때는 `korag_v3/data/candidates/train/train_audit_decisions.json`을 고치고 스크립트 93, 100을 다시 실행한다.','',
 f'- 활성 {len(act)}문항, 문서 {len(dc)}개 / 제외 {len(exc)}문항','',
 '## 출처 구분','','| 출처 | 개수 |','|---|---|']+[f'| {k} | {v} |' for k,v in oc.most_common()]+['',
 '(그대로 = 원본 질문·답 유지, 수정 = 원본을 고침, 새로 만듦 = 우리가 직접 만듦)','',
 '## 문서별 문항 수(많은 순)','','| 문서 | 개수 |','|---|---|']+[f'| {k} | {v} |' for k,v in dc.most_common()]+['','---','']
cur=None
for x in act:
    if x['doc']!=cur:
        cur=x['doc']; L+=[f'## 문서: {short(cur)}','']
    L+=[f'### {x["new_no"]}번 (기존 {x["no"]})  ·  {x["origin"]}',f'- 근거 쪽: {pg(x)}',f'- 질문: {x["new_question"]}',f'- 답: {x["new_answer"]}','']
if exc:
    L+=['---','','# 제외한 문항','']+[f'- {x["no"]}: {reason(x)}' for x in sorted(exc,key=lambda y:y['no'])]+['']
open('korag_v3/data/reviews/train/train_v3_final_view.md','w',encoding='utf-8').write('\n'.join(L))
print('활성',len(act),'제외',len(exc),oc,'문서',len(dc))
