"""문서의 쪽 본문을 화면에 찍는다(문항 초안 작성용, 읽기만 함).
실행(프로젝트 폴더):
  PYTHONIOENCODING=utf-8 uv run python korag_v3/scripts/common/94_show_pages.py "<파일 이름 일부>" [시작쪽] [끝쪽]
  - 파일 이름 일부가 여러 문서와 맞으면 목록만 보여 준다.
  - 쪽을 안 쓰면 문서의 쪽 수와 각 쪽 앞 60자만 보여 준다(목차 확인용).
"""
import json, re, sys

CORPUS = 'korag/data/source/corpus_pages.jsonl'
key = sys.argv[1]
docs = {}
for l in open(CORPUS, encoding='utf-8'):
    r = json.loads(l)
    docs.setdefault(r['file'], {})[r['page']] = r
hit = [f for f in docs if key in f]
if len(hit) != 1:
    print('맞는 문서', len(hit), '개:')
    for f in hit:
        print(' -', f, f'({len(docs[f])}쪽)')
    sys.exit(0)
f = hit[0]
pg = docs[f]
print('문서:', f, f'| 쪽 수 {len(pg)} | 쪽 번호 범위 {min(pg)}~{max(pg)}')
if len(sys.argv) < 3:
    for p in sorted(pg):
        print(p, re.sub(r'\s+', ' ', pg[p]['text'])[:60])
    sys.exit(0)
a = int(sys.argv[2])
b = int(sys.argv[3]) if len(sys.argv) > 3 else a
for p in sorted(pg):
    if a <= p <= b:
        print(f'\n[[쪽 {p}]]')
        print(pg[p]['text'])
