"""학습 점검 156문항에서 '질문만으로 문서·연도·기준 시점이 특정되는가'가 의심되는 문항에 표시만 한다(질문·답변은 고치지 않음).
표시 기준(자동, 참고용):
 A 답변·근거에 연도나 기준 시점이 있는데 질문에는 시점 표현이 없음
 B 질문에 지시어(이/해당/이번/본/위/목차/표/A 직원 등)가 있어 문서를 봐야만 뜻이 정해짐
 C 같은 계열의 다른 문서(연도만 다른 제목)가 코퍼스에 있는데 질문에 연도가 없음
 D 근거 쪽에 'OO년(말) 기준' 표기가 있고 답변에 수치가 있는데 질문에 시점 표현이 없음
출력: korag_v3/data/reviews/train/train_audit_scope_flags.md, korag_v3/data/results/train/train_audit_scope_flags.json
사용: uv run python korag_v3/scripts/train/90_flag_question_scope.py  (프로젝트 폴더에서)"""
import csv, json, re
from collections import defaultdict

sel = json.load(open("korag/data/candidates/train_selected.json", encoding="utf-8"))["ids"]
cand = {str(int(r["id"])): r for r in csv.DictReader(open("korag/data/candidates/train_candidates_verified.csv", encoding="utf-8-sig", newline=""))}
index = json.load(open("korag_v3/data/results/train/train_audit_v3_index.json", encoding="utf-8"))["index"]
no_of = {v: k for k, v in index.items()}
dec = {x["no"]: x for x in json.load(open("korag_v3/data/candidates/train/train_audit_decisions.json", encoding="utf-8"))["items"]}
docs = set()
for l in open("korag/data/source/corpus_pages.jsonl", encoding="utf-8"):
    docs.add(json.loads(l)["file"])

TIME = re.compile(r"(20\d\d|[’'‘]\d\d|\d{2,4}\s*년|\d+\s*월|\d\s*분기|상반기|하반기|연도|기준|올해|작년|지난해|당초|현재)")
DEIXIS = re.compile(r"(^|\s)(이|해당|이번|본|위|상기)\s?(사업|문서|계획|제도|프로그램|기관|내용|방안|정책|행사)|목차|부표|표\s?\d|[A-Z]\s?직원|위 사례|이 사례")


def norm(name):
    n = re.sub(r"\.pdf$", "", name)
    n = re.sub(r"^\d{6}\s*(\([^)]*\))?\s*", "", n)
    n = re.sub(r"[\d’'‘~\-–_.,()\[\]★ ]+", "", n)
    n = re.sub(r"(20\d\d|\d{2,4}년)", "", n)
    return n


corpus = {}
for l in open("korag/data/source/corpus_pages.jsonl", encoding="utf-8"):
    d = json.loads(l)
    corpus[(d["file"], int(d["page"]))] = re.sub(r"\s+", " ", d.get("text_tables") or d["text"])
BASIS = re.compile(r"([’'‘]\d\d|20\d\d)\s*년\s*(말|도|\d+월)?\s*(말\s*)?기준")
groups = defaultdict(set)
for d in docs:
    groups[norm(d)].add(d)


def fk(d):
    return d if d.endswith(".pdf") else d + ".pdf"


out = []
for cid in sel:
    c = cand[str(int(cid))]
    rid = "korag:" + str(int(cid))
    no = no_of.get(rid, "?")
    q, a = c["question"].strip(), c["answer"].strip()
    flags = []
    if TIME.search(a) and not TIME.search(q):
        flags.append("A 답변에 시점·기준이 있는데 질문엔 없음")
    if DEIXIS.search(q):
        flags.append("B 질문에 지시어/표·목차/익명 표현")
    pgs = (dec.get(no) or {}).get("pages") or [int(p) for p in re.split(r"[,\s]+", c["claimed"].strip()) if p.isdigit()]
    basis = [m.group(0) for p in pgs for m in BASIS.finditer(corpus.get((fk(c["doc"]), p), ""))]
    if basis and re.search(r"\d", a) and not TIME.search(q):
        flags.append("D 근거 쪽에 '" + basis[0] + "' 표기, 질문엔 시점 없음")
    sib = groups.get(norm(c["doc"]), set()) - {fk(c["doc"])}
    if sib and not re.search(r"20\d\d|[’']\d\d|\d{2,4}\s*년", q):
        flags.append(f"C 같은 계열 다른 문서 {len(sib)}개")
    if flags:
        d = dec.get(no)
        out.append({"no": no, "row_id": rid, "doc": c["doc"], "question": q, "answer": a, "flags": flags,
                    "already_rewritten": bool(d and d.get("question_new")), "question_new": (d or {}).get("question_new"),
                    "human_check": "필요(자동 표시, 사람 확인 전)"})
out.sort(key=lambda x: (int(x["no"].split("-")[0]) if x["no"] != "?" else 99, int(x["no"].split("-")[1]) if x["no"] != "?" else 0))
json.dump(out, open("korag_v3/data/results/train/train_audit_scope_flags.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
L = ["# 질문 문서·시점 특정 의심 목록 (자동 표시, 질문·답변은 고치지 않음)", "",
     "기준 A: 답변에 연도·기준 시점이 있는데 질문엔 없음 / B: 질문에 지시어·표·목차·익명 표현 / C: 같은 계열 다른 문서가 코퍼스에 있는데 질문에 연도 없음.",
     "모두 **사람 확인이 필요한 후보**입니다(자동 표시는 틀릴 수 있음). 이미 점검에서 질문을 고친 문항은 '고침'으로 표시했습니다.", "",
     "| 번호 | 표시 | 이미 | 질문 |", "|---|---|---|---|"]
for x in out:
    L.append(f"| {x['no']} | {' / '.join(f[0] for f in x['flags'])} | {'고침' if x['already_rewritten'] else '-'} | {x['question'][:60]} |")
for x in out:
    L += ["", f"### {x['no']} ({x['row_id']}) — {', '.join(x['flags'])}", f"- 문서: {x['doc']}", f"- 질문: {x['question']}" + (f"\n- (점검에서 고친 질문: {x['question_new']})" if x["question_new"] else ""), f"- 원본 답변: {x['answer']}", "- 사람 확인: (필요 없음 / 질문에 정보 추가 / 제외) →"]
open("korag_v3/data/reviews/train/train_audit_scope_flags.md", "w", encoding="utf-8").write("\n".join(L))
from collections import Counter
print(len(sel), "문항 중 표시", len(out), "개 /", dict(Counter(f[0] for x in out for f in x["flags"])), "/ 이미 고침", sum(x["already_rewritten"] for x in out))
