"""원본 학습 156문항(엣지 24 제외)의 '질문 + 원본 답변'이 믿을 만한지 사람이 확인하기 쉽게 정리한다(배치 20개).
- 원본 답변(데이터셋의 AI 생성 답변)을 문장·절로 나눠, 근거를 찾을 쪽들에서 가장 비슷한 부분(근거 문구)과 상태(✅ 근거 있음 / ⚠ 약함 / ❌ 못 찾음)를 보여 준다.
- 근거를 찾을 쪽 = v2 학습 입력에 들어간 쪽(있으면) + 원본이 가리키는 쪽(claimed + offset, 모두). v2에 없는 10문항은 원본이 가리키는 쪽만.
- 상태 규칙: 문장 속 수치가 쪽들에 없으면 ❌, 아니면 글자 2-gram 겹침 0.55 이상 ✅, 0.35~0.55 ⚠, 0.35 미만 ❌. 자동 표시는 참고용이다.
- 순서: 원본 출처가 여러 쪽인 문항을 맨 앞, 나머지는 의심도 높은 순.
출력: korag_v3/data/reviews/train/train_audit_v3_NN.md (깃허브 제외), korag_v3/data/results/train/train_audit_v3_index.json (번호 → 문항 id)
사용: uv run python korag_v3/scripts/train/89_make_train_audit_v3.py [만들 배치 수, 기본 1]  (프로젝트 폴더에서)"""
import csv
import json
import re
import sys

BATCH = 20
N_BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
sel = json.load(open("korag/data/candidates/train_selected.json", encoding="utf-8"))["ids"]
cand = {str(int(r["id"])): r for r in csv.DictReader(open("korag/data/candidates/train_candidates_verified.csv", encoding="utf-8-sig", newline=""))}
v2 = {r["row_id"]: r for r in (json.loads(l) for l in open("korag/colab/upload/train_sft_korag_v2.jsonl", encoding="utf-8"))}
corpus = {}
for l in open("korag/data/source/corpus_pages.jsonl", encoding="utf-8"):
    d = json.loads(l)
    corpus[(d["file"], int(d["page"]))] = re.sub(r"\s+", " ", d.get("text_tables") or d["text"]).strip()
HEAD = re.compile(r"^\[문서(\d+)\] (.*) \((\d+)쪽\)$")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def grams(s):
    s = re.sub(r"[\s,]+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def fkey(name):
    return name if name.endswith(".pdf") else name + ".pdf"


def input_pages(user):
    ctx = user.split("지문:\n", 1)[1].split("\n\n질문:\n")[0]
    out = []
    for line in ctx.split("\n"):
        m = HEAD.match(line)
        if m:
            out.append((m.group(2), int(m.group(3))))
    return out


def split_sentences(t):
    parts = re.split(r"(?<=[다요음임함됨])\.\s+|(?<=며),\s+", t.strip())
    return [p.strip() for p in parts if p.strip()]


def finish(c):
    for a, b in (("하였으며", "하였습니다"), ("였으며", "였습니다"), ("이며", "입니다"), ("하며", "합니다"), ("으며", "습니다")):
        if c.endswith(a):
            return c[:-len(a)] + b + "."
    return c if c.endswith(".") else c + "."


def best_match(sent, pages):
    g = grams(sent)
    best = (0.0, None, "")
    w = max(80, min(260, int(len(sent) * 1.6)))
    for key, t in pages:
        for i in range(0, max(1, len(t) - w + 1), 15):
            win = t[i:i + w]
            sc = len(g & grams(win)) / max(1, len(g))
            if sc > best[0]:
                best = (sc, key, win)
    return best


def nums_in(s):
    return [n.replace(",", "") for n in NUM.findall(s) if ("." in n or len(n.replace(",", "")) >= 2)]


def has_num(n, ctx):
    if n in ctx:
        return True
    if len(n) == 4 and n.startswith("20"):
        yy = n[2:]
        return bool(re.search(r"['’‘]" + yy + r"(?!\d)", ctx) or re.search(r"(?<!\d)" + yy + r"년", ctx))
    return False


def analyze(pages):
    ctx_flat = re.sub(r"[\s,]+", "", " ".join(t for _, t in pages))
    sents, score = [], 0
    return ctx_flat, sents, score


def run(pages, ans):
    ctx_flat = re.sub(r"[\s,]+", "", " ".join(t for _, t in pages))
    sents, score = [], 0
    for s in split_sentences(ans):
        sc, key, win = best_match(s, pages)
        miss = [n for n in nums_in(s) if not has_num(n, ctx_flat)]
        status = "❌" if (miss or sc < 0.35) else ("✅" if sc >= 0.55 else "⚠")
        score += {"❌": 3, "⚠": 1, "✅": 0}[status] + 2 * len(miss)
        sents.append({"text": s, "overlap": round(sc, 2), "status": status, "missing": miss, "key": key, "evidence": win})
    return sents, score


def collect(c, rid, gold_pages):
    inp = input_pages(v2[rid]["messages"][1]["content"]) if rid in v2 else []
    pages, seen = [], set()
    for f, p in inp + [(c["doc"], p) for p in gold_pages]:
        k = (fkey(f), p)
        if k in seen or k not in corpus:
            continue
        seen.add(k)
        pages.append((k, corpus[k]))
    return pages


items = []
for cid in sel:
    c = cand[str(int(cid))]
    rid = "korag:" + str(int(cid))
    off = int(float(c["offset"] or 0))
    claimed = [int(p) for p in re.split(r"[,\s]+", c["claimed"].strip()) if p.isdigit()]
    gold = [p + off for p in claimed]                       # 정렬(번호 고정)에 쓰는 쪽: 보정한 쪽
    gold_show = gold + ([p for p in claimed] if off else [])  # 화면 근거: 보정 전 쪽도 함께
    ans = c["answer"].strip()
    _, order_score = run(collect(c, rid, gold), ans)
    sents, _ = run(collect(c, rid, gold_show), ans)
    good = [x["text"] for x in sents if x["status"] == "✅"]
    prop = None if all(x["status"] == "✅" for x in sents) else (" ".join(finish(t) for t in good) if good else "(근거 있는 문장이 없음: 제외 권장)")
    kind = v2[rid]["kind"] if rid in v2 else "제외됨(v2에 없음)"
    items.append({"id": str(int(cid)), "doc": c["doc"], "q": c["question"].strip(), "claimed": c["claimed"], "gold": gold_show, "kind": kind,
                  "sents": sents, "score": order_score, "prop": prop, "multi": len(claimed) > 1, "off": off})
items.sort(key=lambda x: (not x["multi"], -x["score"], int(x["id"])))
index = {}
LAB = {"answerable": "학습: 정답 있음", "refusal_natural": "학습: 거절(검색이 못 가져옴)"}
for b in range(1, N_BATCH + 1):
    chunk = items[(b - 1) * BATCH:b * BATCH]
    L = [f"# 학습 데이터 점검 {b}번 배치 ({len(chunk)}개)", "",
         "원본 데이터셋의 **질문과 답변(AI가 만든 것, 제가 고치지 않음)**이 쪽 원문으로 뒷받침되는지 확인하는 문서입니다. 자동 표시(✅ 근거 있음 / ⚠ 약함 / ❌ 못 찾음)는 참고용이고 최종 판단은 사용자가 합니다.",
         "판정은 채팅에 \"1-03 제외, 1-07 수정: 문구\" 식으로 적어 주세요(적지 않으면 유지). 아쉬운 점은 같이 말해 주시면 DPO용 피드백으로 기록합니다.", "",
         "| 번호 | 쪽 수 | 의심 | 질문 |", "|---|---|---|---|"]
    for j, it in enumerate(chunk, 1):
        no = f"{b}-{j:02d}"
        index[no] = "korag:" + it["id"]
        flag = ("❌ " * sum(s["status"] == "❌" for s in it["sents"]) + "⚠ " * sum(s["status"] == "⚠" for s in it["sents"])).strip()
        L.append(f"| {no} | {len(set(it['gold']))}쪽{' (여러 쪽)' if it['multi'] else ''}{' 보정값' if it['off'] else ''} | {flag or '-'} | {it['q'][:45]} |")
    for j, it in enumerate(chunk, 1):
        no = f"{b}-{j:02d}"
        L += ["", "---", f"### {no}  (korag:{it['id']})  [{LAB.get(it['kind'], it['kind'])}]", f"- **질문**: {it['q']}",
              f"- **원본 답변**: {' '.join(s['text'] for s in it['sents'])}", f"- 원본이 가리키는 쪽: {it['doc']} {it['claimed']}쪽" + (f" (**쪽 보정값 {it['off']:+d}가 있는 문항: 원본 쪽과 보정한 쪽을 모두 찾음**)" if it["off"] else ""),
              "- **문장별 근거 확인**:"]
        for s in it["sents"]:
            where = f" ← {s['key'][0]} ({s['key'][1]}쪽)" if s["key"] else ""
            L += [f"  - {s['status']} 「{s['text']}」 (겹침 {s['overlap']}" + (f", 쪽들에 없는 수치 {s['missing']}" if s["missing"] else "") + ")", f"    - 근거 문구{where}: …{s['evidence']}…"]
        if it["prop"]:
            L.append(f"- **제안 수정안**(✅ 문장·절만 남김, 어미는 다듬어 주세요): {it['prop']}")
        L.append("- 사용자 판정: (유지 / 수정 / 제외) →")
    open(f"korag_v3/data/reviews/train/train_audit_v3_{b:02d}.md", "w", encoding="utf-8").write("\n".join(L))
json.dump({"order": ["korag:" + it["id"] for it in items], "index": index}, open("korag_v3/data/results/train/train_audit_v3_index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
from collections import Counter
print(len(items), "문항, 여러 쪽", sum(it["multi"] for it in items), "/ 상태", dict(Counter(s["status"] for it in items for s in it["sents"])), "/ 배치", N_BATCH, "개 생성")
print("쪽을 못 찾은 문항:", [it["id"] for it in items if not it["sents"] or all(s["key"] is None for s in it["sents"])])
