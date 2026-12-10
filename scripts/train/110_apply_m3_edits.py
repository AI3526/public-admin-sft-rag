"""dpo_pairs_v3b_view.md에서 사용자가 고친 내용을 선호쌍 파일에 반영한다.
- M3 쌍: `- 덧붙일 문장:` 줄의 문장을 반영('삭제'라고 쓰면 그 쌍을 뺌)
- 그 밖의 쌍(M2 등): `- rejected:` 부분([답변] 줄과 [출처] 줄 전체)을 고친 대로 반영
- chosen은 학습 정답이라 이 스크립트가 바꾸지 않는다.
- 고치지 않은 쌍은 그대로 둔다(실행해도 안전). 실행(프로젝트 폴더에서): uv run python korag_v3/scripts/train/110_apply_m3_edits.py"""
import json, re, difflib
MD = "korag_v3/data/reviews/train/dpo_pairs_v3b_view.md"
PAIRS = "korag_v3/data/results/train/dpo_pairs_v3b_DRAFT"
blocks = {}
for blk in re.split(r"^#### ", open(MD, encoding="utf-8").read(), flags=re.M)[1:]:
    pid = blk.split(" ")[0].strip()
    add = re.search(r"^- 덧붙일 문장:[ \t]*(.*)$", blk, flags=re.M)
    lines = blk.split("\n")
    rej = None
    for i, ln in enumerate(lines):
        if ln.startswith("- rejected: "):
            j = i + 1
            while j < len(lines) and lines[j].strip() != "" and not lines[j].startswith("- 덧붙일 문장:"):
                j += 1
            rej = "\n".join([ln[len("- rejected: "):]] + lines[i + 1:j]).strip()
            break
    blocks[pid] = {"add": add.group(1).strip() if add else None, "rej": rej}
P = json.load(open(PAIRS + ".json", encoding="utf-8"))
out, dropped, changed = [], [], []
for p in P:
    b = blocks.get(p["pair_id"])
    if b:
        new = p["rejected"]
        if p["type"].startswith("M3"):
            s = b["add"]
            if s == "삭제":
                dropped.append(p["pair_id"]); continue
            body, tail = (p["chosen"].rsplit("\n[출처]", 1) + [""])[:2]
            old_add = p["rejected"].rsplit("\n[출처]", 1)[0][len(body):].strip()
            if b["rej"] and b["rej"] != p["rejected"] and (not s or s == old_add):
                new = b["rej"]  # `rejected:` 줄에서 직접(문장 중간에) 고친 경우
            elif s:
                new = body + " " + s + "\n[출처]" + tail  # `덧붙일 문장:` 줄을 고친 경우(끝에 붙임)
            else:
                dropped.append(p["pair_id"]); continue
            sm = difflib.SequenceMatcher(None, p["chosen"], new, autojunk=False)
            if any(op not in ("equal", "insert") for op, *_ in sm.get_opcodes()):
                print("경고:", p["pair_id"], "rejected에서 chosen의 글자가 바뀌거나 빠졌습니다(문장을 끼워 넣기만 해야 함)")
        elif b["rej"]:
            new = b["rej"]
        if new != p["rejected"]:
            changed.append(p["pair_id"]); p["rejected"] = new
    out.append(p)
json.dump(out, open(PAIRS + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(PAIRS + ".jsonl", "w", encoding="utf-8") as f, open("korag_v3/colab/upload/dpo_pairs_v3b.jsonl", "w", encoding="utf-8") as g:
    for p in out:
        line = json.dumps({k: p[k] for k in ("pair_id", "type", "prompt", "chosen", "rejected")}, ensure_ascii=False) + "\n"
        f.write(line); g.write(line)
print("쌍", len(out), "/ 고친 쌍", len(changed), changed, "/ 뺀 쌍", dropped)
