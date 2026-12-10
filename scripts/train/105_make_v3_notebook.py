"""KoRAG v3 SFT 학습 노트북 생성: 설치 -> 모델 불러오기(4,096토큰) -> 학습 파일 올리기 -> 시험 실행(3스텝, 시간·메모리 재기) -> 본 학습 -> 형식 점검 -> 보관.
평가(개발 28·엣지 58)는 문항을 잠근 뒤 별도 노트북으로 만든다. 이 노트북은 학습만 한다.
사용(프로젝트 폴더에서): uv run python korag_v3/scripts/train/105_make_v3_notebook.py"""
import json, os
ORIG = "finance/reference/kant-unsloth-finance-sft.ipynb"
orig = json.load(open(ORIG, encoding="utf-8"))["cells"]
src = lambda i: "".join(orig[i]["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(True)}

LOAD = src(4).replace("MAX_LENGTH = 2048", "MAX_LENGTH = 4096     # v3: 입력 최대 3,712 + 출력 384 (D64)")
assert "MAX_LENGTH = 4096" in LOAD

DATA_CELL = r'''import json, os
TRAIN_FILE = "train_sft_v3.jsonl"      # 최종 학습 파일(210개). 시험 실행(3스텝)과 본 학습 모두 같은 파일을 쓴다
def find(name):
    for d in ("/content", "/content/upload", "."):
        if os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
if find(TRAIN_FILE) is None:
    from google.colab import files
    files.upload()       # 학습 파일을 올리세요
    assert find(TRAIN_FILE), TRAIN_FILE + " 파일이 없습니다"
DATA = {"train": [json.loads(l) for l in open(find(TRAIN_FILE), encoding="utf-8") if l.strip()]}
print(TRAIN_FILE, len(DATA["train"]), "개")'''

PROMPT_CELL = r'''import os, json, torch
SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 답하세요. 질문이 묻는 내용을 빠짐없이, 불필요한 설명 없이 쓰세요. 지문에 답이 있으면 답하고, 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. 수치·계획·전망처럼 문서나 연도에 따라 값이 달라지는 내용은 어느 문서(연도) 기준인지 함께 밝히세요. 설명이나 정의처럼 기준이 필요 없는 내용은 밝히지 않아도 됩니다. 아래 형식으로 답하세요.\n"
          "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")
template_kwargs = {"enable_thinking": False}
generation = {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
OUT = "/content/out"; os.makedirs(OUT, exist_ok=True)
# 학습 파일의 시스템 문구가 위와 같은지 확인(학습·평가·서비스가 같은 문구를 써야 함)
bad = [r["row_id"] for r in DATA["train"] if r["messages"][0]["content"] != SYSTEM]
assert not bad, f"시스템 문구가 다른 학습 예시: {bad[:5]}"

def answer_messages(msgs):
    ids = torch.tensor([tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **template_kwargs)], device=model.device)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **generation,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True).strip()'''

TRAIN_PREP = r'''# 학습 전 확인: 답변 부분만 학습 대상인지, 입력+출력이 4,096토큰 안인지 본다
EPOCHS = 3
from datasets import Dataset
from collections import Counter
features = []
for r in DATA["train"]:
    msgs = r["messages"]
    prefix = tokenizer.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True, **template_kwargs)
    target = tokenizer(msgs[2]["content"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = prefix + target
    assert len(prefix) + generation["max_new_tokens"] <= MAX_LENGTH and len(ids) <= MAX_LENGTH, r["row_id"]
    assert len(target) > 1
    features.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prefix) + target})
train_data = Dataset.from_list(features)
lens = sorted(len(f["input_ids"]) for f in features)
print("학습 예시", len(train_data), dict(Counter(r["kind"] for r in DATA["train"])))
print("토큰 길이 중앙값", lens[len(lens) // 2], "/ 90%", lens[int(len(lens) * .9)], "/ 최대", lens[-1], "/ 합계", sum(lens))
print("스텝 수(배치 4 기준)", EPOCHS * len(train_data) // 4)
for kind in ("answerable", "refusal_natural", "refusal_B", "edge_D"):
    j = next((i for i, r in enumerate(DATA["train"]) if r["kind"] == kind), None)
    if j is not None: print(f"[{kind}] 학습하는 답:", tokenizer.decode([x for x in features[j]["labels"] if x != -100])[:200])'''

TRAIN_CELL = src(11).replace("num_train_epochs=1", "num_train_epochs=EPOCHS").replace("save_steps=16", "save_steps=1000").replace("kant-finance-sft-", "kant-korag-v3-sft-")
RUN_BLOCK = '''SMOKE_TEST = True     # True: 3스텝만 돌려 시간·메모리를 잰다(저장 안 함). 끝나면 False로 바꾸고 세션을 다시 시작해 2번부터 다시 실행
RUN_NAME = "run1"     # 중간에 끊겼을 때 같은 학습을 이어서 하려면 이 이름을 그대로 둔다. 처음부터 새로 하려면 다른 이름(예: run2)
import hashlib
if SMOKE_TEST:
    run_dir = Path(mkdtemp(prefix="kant-korag-v3-smoke-", dir="/content"))
else:
    from google.colab import drive
    drive.mount("/content/drive")   # 체크포인트를 내 구글 드라이브에 저장 → 세션이 끊겨도 남는다
    run_dir = Path("/content/drive/MyDrive/kant_korag_v3_sft") / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
data_id = hashlib.sha256(open(find(TRAIN_FILE), "rb").read()).hexdigest()[:16] + f"/epochs{EPOCHS}"
id_file = run_dir / "data_id.txt"
if id_file.exists() and id_file.read_text().strip() != data_id:
    raise RuntimeError(f"RUN_NAME={RUN_NAME}은 다른 학습 파일·EPOCHS로 만든 체크포인트입니다. 이어서 하면 안 되니 RUN_NAME을 바꾸세요.")
id_file.write_text(data_id)
print("저장 위치", run_dir)'''
RUN_LINE = 'run_dir = Path(mkdtemp(prefix="kant-korag-v3-sft-", dir="/content"))'
assert RUN_LINE in TRAIN_CELL
TRAIN_CELL = TRAIN_CELL.replace(RUN_LINE, RUN_BLOCK, 1)
TRAIN_CELL = TRAIN_CELL.replace("save_steps=1000, save_total_limit=1", "save_steps=10, save_total_limit=2", 1)
assert "save_steps=10, save_total_limit=2" in TRAIN_CELL
TRAIN_CELL = TRAIN_CELL.replace("    remove_unused_columns=False,\n)", "    remove_unused_columns=False, **({'max_steps': 3} if SMOKE_TEST else {}),\n)")
SMOKE_TAIL = '''from transformers.trainer_utils import get_last_checkpoint
last_ckpt = get_last_checkpoint(str(run_dir / "trainer")) if (run_dir / "trainer").exists() else None
print("체크포인트에서 이어서 학습:", last_ckpt) if last_ckpt else print("처음부터 학습")
result = trainer.train(resume_from_checkpoint=last_ckpt)
if SMOKE_TEST:
    sec = result.metrics["train_runtime"] / 3
    full = sec * EPOCHS * len(train_data) / 4
    print(f"3스텝 {result.metrics['train_runtime']:.0f}초 → 스텝당 {sec:.0f}초, 본 학습 예상 약 {full / 60:.0f}분 ({EPOCHS} epoch)")
    print("최대 할당 VRAM (GiB)", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("→ 시간이 괜찮으면 SMOKE_TEST=False로 바꾸고, 런타임 → 세션 다시 시작 후 2번부터 다시 실행하세요. 너무 길면 EPOCHS를 2로 줄이는 것을 상의하세요.")
    raise SystemExit("시험 실행 끝(저장 안 함)")
'''
TRAIN_CELL = TRAIN_CELL.replace("result = trainer.train()\n", SMOKE_TAIL, 1)
assert "SMOKE_TEST = True" in TRAIN_CELL and "max_steps" in TRAIN_CELL and "SystemExit" in TRAIN_CELL and "resume_from_checkpoint" in TRAIN_CELL

LOG_CELL = r'''import json
json.dump(trainer.state.log_history, open(f"{OUT}/train_log_v3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
steps = [h["step"] for h in trainer.state.log_history if "loss" in h]
loss = [h["loss"] for h in trainer.state.log_history if "loss" in h]
plt.figure(figsize=(8, 4)); plt.plot(steps, loss, alpha=0.4, label="매 스텝")
k = 10; avg = [sum(loss[max(0, i - k + 1):i + 1]) / len(loss[max(0, i - k + 1):i + 1]) for i in range(len(loss))]
plt.plot(steps, avg, label="10스텝 이동평균"); plt.xlabel("step"); plt.ylabel("loss"); plt.legend()
plt.savefig(f"{OUT}/train_loss_v3.png", dpi=120)
print("저장:", f"{OUT}/train_log_v3.json", f"{OUT}/train_loss_v3.png", "/ 스텝 수", len(loss), "/ 마지막 10스텝 평균", round(sum(loss[-10:]) / 10, 4))'''

CHECK_CELL = r'''# 형식 점검(평가 아님): 학습 예시 3개(답함 2, 거절 1)에 답하게 해서 [답변]/[출처] 형식이 지켜지는지만 본다
FastLanguageModel.for_inference(model); model.eval()
picks = [next(r for r in DATA["train"] if r["kind"] == k) for k in ("answerable", "refusal_natural", "answerable")]
for r in picks:
    print("질문:", r["messages"][1]["content"].split("질문:")[-1].strip()[:80])
    print("모델:", answer_messages(r["messages"][:2]))
    print("정답:", r["messages"][2]["content"][:120], "\n")'''

cells = [
 md("""# KoRAG 행정 SFT v3 학습 노트북
순서: 설치 → 모델 불러오기(4,096토큰) → 학습 파일 올리기 → **시험 실행(3스텝)** → 본 학습 → 형식 점검 → 결과 보관.

- **v3 = 입력 형식이 새로 바뀜**(D64·D65): 하이브리드(BM25+KURE) 검색 결과를 쪽 단위로 3,712토큰까지 채운 입력. 프롬프트는 v1 그대로, LoRA r=16, alpha=32.
- GPU는 **L4 또는 A100**(T4 불가). 입력이 길어서(예시당 약 2,800~3,300토큰) v1·v2보다 오래 걸립니다. 그래서 **시험 실행으로 시간과 메모리부터 잽니다**.
- 토큰이나 비밀번호는 넣지 않습니다.
- 평가(개발 28·엣지 58)는 문항을 잠근 뒤 별도 노트북에서 합니다. 이 노트북은 학습만 합니다."""),
 md("## 1. 패키지 설치 (끝나면 런타임 → 세션 다시 시작)"), code(src(2)),
 md("## 2. 기본 모델 불러오기 (MAX_LENGTH = 4096)"), code(LOAD),
 md("## 3. 학습 파일 불러오기\n`train_sft_v3.jsonl`(최종) 또는 `train_sft_v3_DRAFT.jsonl`(초안, `TRAIN_FILE`로 고름)을 올립니다."), code(DATA_CELL),
 md("## 4. 공통 프롬프트와 답변 함수\n학습 파일의 시스템 문구가 v1과 같은지도 확인합니다."), code(PROMPT_CELL),
 md("""## 5. 학습 설정(학습 전에 확정, 기록용)
- 데이터: 학습 파일(답함 + 거절 + 학습 엣지). 거절 비율은 약 22%.
- `EPOCHS = 3`, LoRA r=16, alpha=32, 학습률 1e-4, 실제 배치 4(1×4). 답변 부분만 학습합니다.
- 시험 실행 결과 너무 오래 걸리면 EPOCHS를 줄이는 것을 먼저 상의합니다(임의로 바꾸지 않기)."""),
 code(TRAIN_PREP),
 md("""## 6. LoRA 학습
**처음에는 `SMOKE_TEST = True`(3스텝)** 로 시간과 VRAM만 확인합니다. 괜찮으면 `SMOKE_TEST = False`로 바꾸고 **런타임 → 세션 다시 시작**한 뒤 2번부터 다시 실행해서 본 학습을 합니다(어댑터가 이미 붙은 모델에는 다시 학습을 못 하게 막아 둠).

**중간에 끊겼을 때(이어서 학습)**: 본 학습은 10스텝마다 체크포인트를 **구글 드라이브**(`MyDrive/kant_korag_v3_sft/run1`)에 저장합니다. 세션이 끊기면 1번(설치) → 세션 재시작 → 2·3·4·5번 → 6번을 **같은 설정(`RUN_NAME`, 학습 파일, EPOCHS)** 으로 다시 실행하면 마지막 체크포인트에서 이어서 합니다. 처음부터 새로 하려면 `RUN_NAME`을 바꾸세요. 학습 파일이나 EPOCHS가 다르면 오류로 막습니다. 드라이브에 약 1~2GB가 필요합니다."""),
 code(TRAIN_CELL),
 md("### 학습 로그 저장"), code(LOG_CELL),
 md("## 7. 형식 점검\n평가가 아니라 형식(`[답변]`, `[출처]`)이 지켜지는지만 봅니다."), code(CHECK_CELL),
 md("## 8. 결과 보관\n어댑터와 로그를 내려받으세요. 런타임이 끝나면 사라집니다."),
 code('''import shutil
shutil.make_archive("/content/adapter_korag_v3", "zip", str(adapter_dir))
shutil.make_archive("/content/train_out_korag_v3", "zip", OUT)
print("받을 파일: /content/adapter_korag_v3.zip, /content/train_out_korag_v3.zip")
try:
    from google.colab import files
    files.download("/content/adapter_korag_v3.zip"); files.download("/content/train_out_korag_v3.zip")
except Exception as e:
    print("자동 다운로드 실패. 왼쪽 파일 탐색기에서 직접 받으세요.", e)'''),
]
for i, c in enumerate(cells): c["id"] = f"v{i:02d}"
nb = json.load(open(ORIG, encoding="utf-8")); nb["cells"] = cells
path = "korag_v3/colab/korag_v3_sft_run.ipynb"
json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("셀", len(cells), "/ 크기 KB", os.path.getsize(path) // 1024)
