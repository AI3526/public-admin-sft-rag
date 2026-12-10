"""DPO 선호쌍 v3b: v3(67쌍)의 문제(rejected가 너무 쉬움, chosen이 훨씬 김)를 고친 판.
- 유지: R2(12) R3(5) R3b(5) R4(20) (이미 정답과 한 부분만 다른 쌍)
- 교체: R1(25, rejected가 짧은 거절문) -> R1b 8쌍(짧은 chosen만) + M2 수치 바꾸기 16쌍 + M3 지어낸 문장 덧붙이기 16쌍
- 모두 학습 문서(train_sft_v3.jsonl의 answerable)에서만 만들고, chosen은 학습 정답 그대로.
실행(프로젝트 폴더에서): uv run python korag_v3/scripts/train/108_make_dpo_pairs_v3b.py"""
import json, random, re, collections
rng = random.Random(20261209)
OLD = [json.loads(l) for l in open("korag_v3/colab/upload/dpo_pairs_v3.jsonl", encoding="utf-8")]
T = [json.loads(l) for l in open("korag_v3/colab/upload/train_sft_v3.jsonl", encoding="utf-8")]
keep = [p for p in OLD if p["type"].split()[0] in ("R2", "R3", "R3b", "R4")]
used_users = {p["prompt"][1]["content"] for p in OLD}
cand = [t for t in T if t["kind"] == "answerable" and t["messages"][1]["content"] not in used_users]
rng.shuffle(cand)
FIX_NUM = False  # 사용자가 본 첫 판(dpo2-001~)과 같은 쌍을 유지하려고 기본 False. True면 개월·날짜·범위 숫자를 제외(수치 바꾸기가 어색한 쌍 방지)
NUM = re.compile(r"(?<![~\-\d,\.])(\d[\d,]*\.?\d*)(%p|%|명|개(?!월)|곳|건|억원|조원|만원|점|배)(?![~\-])") if FIX_NUM else re.compile(r"(\d[\d,]*\.?\d*)(%p|%|명|개|곳|건|억원|조원|만원|점|배|일)")
def split_ans(a):
    i = a.rfind("\n[출처]")
    return (a[:i], a[i:]) if i > 0 else (a, "")
def num_swap(ans, ctx):
    body, tail = split_ans(ans)
    for m in NUM.finditer(body):
        val, unit = m.group(1), m.group(2)
        alts = {x.group(1) for x in NUM.finditer(ctx) if x.group(2) == unit and x.group(1) != val and len(x.group(1)) >= max(1, len(val) - 1)}
        alts.discard(val)
        if alts:
            alt = rng.choice(sorted(alts))
            return body[:m.start()] + alt + unit + body[m.end():] + tail
    return None
FAB = ["이는 전년 대비 약 {n}% 증가한 수치입니다.", "관련 예산은 약 {m}억원 규모입니다.", "이 조치는 {y}년부터 전면 시행될 예정입니다.", "이에 따라 {k}개 기관이 추가로 참여하기로 했습니다."]
def fab(ans):
    body, tail = split_ans(ans)
    s = rng.choice(FAB).format(n=rng.randint(5, 40), m=rng.randint(20, 900), y=rng.choice([2024, 2025, 2026]), k=rng.randint(3, 30))
    if "전면 시행" in s:  # 연도는 답변에 나온 연도로(사용자 수정: 문서 연도와 맞지 않는 연도는 어색함)
        ys = re.findall(r"(20\d\d)년", body)
        s = f"이 조치는 {ys[-1]}년 1월부터 전면 시행될 예정입니다." if ys else "관련 세부 일정은 추후 확정될 예정입니다."
    return body + " " + s + tail
REF = "[답변]: 지문에서 확인할 수 없습니다. 질문과 관련된 내용이 지문에 나와 있지 않습니다.\n[출처]: 없음"
new = []
def mk(t, typ, rej):
    m = t["messages"]
    return {"type": typ, "prompt": m[:2], "chosen": m[2]["content"], "rejected": rej, "src": t["row_id"]}
N_M2, N_M3 = 16, 16   # M3(덧붙임)은 문장을 사용자가 직접 고칠 수 있게 유지(md로 검토). 고친 문장은 110 스크립트로 반영
n2 = n3 = n1 = 0
for t in cand:
    m = t["messages"]; ans, ctx = m[2]["content"], m[1]["content"]
    if n2 < N_M2:
        r = num_swap(ans, ctx)
        if r and r != ans: new.append(mk(t, "M2 수치를 같은 지문의 다른 값으로 바꿈", r)); n2 += 1; continue
    if n3 < N_M3 and len(split_ans(ans)[0]) < 400:
        new.append(mk(t, "M3 지문에 없는 문장을 덧붙임", fab(ans))); n3 += 1; continue
    if n1 < 8 and len(ans) <= 150:
        new.append(mk(t, "R1 답이 있는데 거절함(짧은 답)", REF)); n1 += 1
print("새로 만든 쌍", n2, n3, n1)
allp = keep + new
rng.shuffle(allp)
for i, p in enumerate(allp, 1): p["pair_id"] = f"dpo2-{i:03d}"; p.pop("src", None)
json.dump(allp, open("korag_v3/data/results/train/dpo_pairs_v3b_DRAFT.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open("korag_v3/data/results/train/dpo_pairs_v3b_DRAFT.jsonl", "w", encoding="utf-8") as f, open("korag_v3/colab/upload/dpo_pairs_v3b.jsonl", "w", encoding="utf-8") as g:
    for p in allp:
        line = json.dumps({"pair_id": p["pair_id"], "type": p["type"], "prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]}, ensure_ascii=False) + "\n"
        f.write(line); g.write(line)
c = collections.defaultdict(list)
for p in allp: c[p["type"].split()[0]].append((len(p["chosen"]), len(p["rejected"])))
for k, v in sorted(c.items()): print(k, len(v), "chosen평균", sum(a for a, b in v) // len(v), "rejected평균", sum(b for a, b in v) // len(v))
print("전체", len(allp), "chosen평균", sum(len(p["chosen"]) for p in allp) // len(allp), "rejected평균", sum(len(p["rejected"]) for p in allp) // len(allp))
