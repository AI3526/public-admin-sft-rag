"""KoRAG v3 DPO 학습 노트북 생성: SFT 어댑터에서 출발해 선호쌍(chosen/rejected)으로 DPO를 직접 계산해 학습한다.
- 기준 모델(reference) = SFT 어댑터 그대로. 학습 전에 모든 쌍의 기준 로그확률을 한 번 계산해 저장한다(어댑터를 두 개 붙이지 않음).
- 설치·모델 불러오기·LoRA 설정은 SFT 노트북(105)과 같은 방식을 쓴다.
사용(프로젝트 폴더에서): uv run python korag_v3/scripts/train/107_make_v3_dpo_notebook.py"""
import json, os
ORIG = "finance/reference/kant-unsloth-finance-sft.ipynb"
orig = json.load(open(ORIG, encoding="utf-8"))["cells"]
src = lambda i: "".join(orig[i]["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(True)}

LOAD = src(4).replace("MAX_LENGTH = 2048", "MAX_LENGTH = 4096     # v3: 입력 최대 3,712 + 출력 384 (D64)")
assert "MAX_LENGTH = 4096" in LOAD

DATA_CELL = r'''import json, os, zipfile
DPO_FILE = "dpo_pairs_v3.jsonl"          # 선호쌍(프롬프트, chosen, rejected)
ADAPTER_ZIP = "adapter_korag_v3.zip"     # SFT 어댑터(학습 노트북이 내려준 파일)
def find(name):
    for d in ("/content", "/content/upload", "."):
        if os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
if find(DPO_FILE) is None or find(ADAPTER_ZIP) is None:
    from google.colab import files
    files.upload()       # 선호쌍 파일과 SFT 어댑터 zip을 함께 올리세요
    assert find(DPO_FILE) and find(ADAPTER_ZIP), "두 파일이 모두 필요합니다"
PAIRS = [json.loads(l) for l in open(find(DPO_FILE), encoding="utf-8") if l.strip()]
sft_dir = "/content/adapter_sft"
zipfile.ZipFile(find(ADAPTER_ZIP)).extractall(sft_dir)
from collections import Counter
print(DPO_FILE, len(PAIRS), "쌍", dict(Counter(p["type"].split()[0] for p in PAIRS)))
print("SFT 어댑터", sorted(os.listdir(sft_dir)))'''

PROMPT_CELL = r'''import os, json, torch
SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 답하세요. 질문이 묻는 내용을 빠짐없이, 불필요한 설명 없이 쓰세요. 지문에 답이 있으면 답하고, 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. 수치·계획·전망처럼 문서나 연도에 따라 값이 달라지는 내용은 어느 문서(연도) 기준인지 함께 밝히세요. 설명이나 정의처럼 기준이 필요 없는 내용은 밝히지 않아도 됩니다. 아래 형식으로 답하세요.\n"
          "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")
template_kwargs = {"enable_thinking": False}
generation = {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
OUT = "/content/out"; os.makedirs(OUT, exist_ok=True)
bad = [p["pair_id"] for p in PAIRS if p["prompt"][0]["content"] != SYSTEM]
assert not bad, f"시스템 문구가 다른 쌍: {bad[:5]}"

# 쌍마다 토큰으로 바꾼다: 프롬프트 + 답변(+끝 표시). 학습·평가와 같은 방식(답변 부분만 계산 대상)
feats = []
for p in PAIRS:
    prefix = tokenizer.apply_chat_template(p["prompt"], tokenize=True, add_generation_prompt=True, **template_kwargs)
    enc = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    c, r = enc(p["chosen"]), enc(p["rejected"])
    assert len(prefix) + len(c) <= MAX_LENGTH and len(prefix) + len(r) <= MAX_LENGTH, p["pair_id"]
    feats.append({"id": p["pair_id"], "type": p["type"], "prefix": prefix, "chosen": c, "rejected": r})
lens = sorted(len(f["prefix"]) + max(len(f["chosen"]), len(f["rejected"])) for f in feats)
print("쌍", len(feats), "/ 토큰 길이 중앙값", lens[len(lens) // 2], "/ 최대", lens[-1])
print("chosen 예:", tokenizer.decode(feats[0]["chosen"])[:80].replace("\n", " "))
print("rejected 예:", tokenizer.decode(feats[0]["rejected"])[:80].replace("\n", " "))'''

ATTACH_CELL = r'''# SFT 때와 같은 LoRA 구성(r=16, alpha=32)을 만들고, SFT 어댑터의 가중치를 그대로 넣는다 → 출발점이 SFT 모델
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
if getattr(model, "peft_config", None):
    raise RuntimeError("현재 모델에 이미 어댑터가 있습니다. 2번부터 다시 시작하세요.")
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42,
)
cfg = json.load(open(f"{sft_dir}/adapter_config.json"))
assert cfg["r"] == 16 and cfg["lora_alpha"] == 32, ("SFT 어댑터 설정이 다릅니다", cfg["r"], cfg["lora_alpha"])
sd = load_file(f"{sft_dir}/adapter_model.safetensors")
res = set_peft_model_state_dict(model, sd)
missing = [k for k in res.missing_keys if "lora_" in k]
print("SFT 가중치 개수", len(sd), "/ 못 넣은 LoRA 키", len(missing), "/ 모르는 키", len(res.unexpected_keys))
assert not missing and not res.unexpected_keys, (missing[:3], res.unexpected_keys[:3])
model.print_trainable_parameters()'''

REF_CELL = r'''# 기준 로그확률 계산: 학습 전 모델(= SFT)로 모든 쌍의 chosen/rejected 답변 로그확률을 한 번 계산해 둔다
import time
def seq_logp(net, prefix, target):
    ids = torch.tensor([prefix + target], device="cuda")
    n = len(target)
    try:
        out = net(input_ids=ids, use_cache=False, logits_to_keep=n + 1)
    except TypeError:
        out = net(input_ids=ids, use_cache=False)
    lg = out.logits[0, -(n + 1):-1].float()
    lp = torch.log_softmax(lg, dim=-1).gather(-1, ids[0, -n:, None])[:, 0]
    return lp.sum()

FastLanguageModel.for_inference(model); model.eval()
t0 = time.time(); REF = []
with torch.no_grad():
    for i, f in enumerate(feats):
        REF.append((seq_logp(model, f["prefix"], f["chosen"]).item(), seq_logp(model, f["prefix"], f["rejected"]).item()))
        if i % 20 == 0: print(f"기준 계산 {i + 1}/{len(feats)}", f"{time.time() - t0:.0f}초")
nll = sum(-r[0] / len(f["chosen"]) for r, f in zip(REF, feats)) / len(feats)
print(f"기준 계산 끝 {time.time() - t0:.0f}초 / chosen의 토큰당 평균 손실(NLL) {nll:.3f}")
print("→ 이 값이 작을수록(대략 0.5 이하) SFT 가중치가 제대로 들어간 것입니다. 1.0 이상이면 SFT 어댑터가 안 들어갔을 수 있으니 멈추고 알려 주세요.")'''

TRAIN_CELL = r'''import math, random, time, torch, torch.nn.functional as F
import bitsandbytes as bnb
from pathlib import Path
SMOKE_TEST = True      # True: 2쌍만 돌려 시간·메모리를 잰다(저장 안 함). 끝나면 False로 바꾸고 이 셀부터 다시 실행(모델은 그대로 둠)
BETA, LR, EPOCHS, ACCUM, SFT_COEF, SEED = 0.1, 2e-5, 2, 4, 0.1, 42
# BETA: 기준(SFT)에서 얼마나 벗어나도 되는지(작을수록 많이 허용). SFT_COEF: chosen 답변이 덜 나오게 되는 것을 막는 작은 보조 손실
if SMOKE_TEST:
    run_dir = Path("/content/dpo_smoke"); run_dir.mkdir(exist_ok=True)
else:
    from google.colab import drive
    drive.mount("/content/drive")
    run_dir = Path("/content/drive/MyDrive/kant_korag_v3_dpo/run1"); run_dir.mkdir(parents=True, exist_ok=True)
print("저장 위치", run_dir)

FastLanguageModel.for_training(model); model.train()
params = [p for p in model.parameters() if p.requires_grad]
opt = bnb.optim.AdamW8bit(params, lr=LR, weight_decay=0.0)
rng = random.Random(SEED)
order = []
for ep in range(1 if SMOKE_TEST else EPOCHS):
    idx = list(range(len(feats))); rng.shuffle(idx); order.append(idx[:2] if SMOKE_TEST else idx)
total_steps = max(1, math.ceil(sum(len(o) for o in order) / ACCUM))
warm = min(3, total_steps)
lr_at = lambda s: LR * (s + 1) / warm if s < warm else LR * max(0.0, (total_steps - s) / max(1, total_steps - warm + 1))
log, step, n_in_step = [], 0, 0
acc_loss = acc_margin = acc_ok = acc_dc = acc_dr = 0.0
torch.cuda.reset_peak_memory_stats(); t0 = time.time(); seen = 0
for ep, idx in enumerate(order, 1):
    for i in idx:
        f = feats[i]; rc, rr = REF[i]
        pc = seq_logp(model, f["prefix"], f["chosen"]); pr = seq_logp(model, f["prefix"], f["rejected"])
        z = BETA * ((pc - rc) - (pr - rr))
        loss = -F.logsigmoid(z) + SFT_COEF * (-pc / len(f["chosen"]))
        (loss / ACCUM).backward()
        acc_loss += loss.item(); acc_margin += z.item() / BETA; acc_ok += float(z.item() > 0)
        acc_dc += (pc - rc).item(); acc_dr += (pr - rr).item(); n_in_step += 1; seen += 1
        if seen <= 3: print(f"[{f['id']} {f['type'].split()[0]}] 손실 {loss.item():.3f} (처음에는 약 0.69+보조손실이어야 함)")
        if n_in_step == ACCUM or (i == idx[-1] and ep == len(order)):
            for g in opt.param_groups: g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            rec = {"step": step + 1, "epoch": ep, "loss": acc_loss / n_in_step, "margin": acc_margin / n_in_step, "acc": acc_ok / n_in_step,
                   "chosen_logp_change": acc_dc / n_in_step, "rejected_logp_change": acc_dr / n_in_step}
            log.append(rec); step += 1; n_in_step = 0; acc_loss = acc_margin = acc_ok = acc_dc = acc_dr = 0.0
            print(f"스텝 {rec['step']}/{total_steps} 손실 {rec['loss']:.3f} 선호 정확도 {rec['acc']:.2f} chosen 변화 {rec['chosen_logp_change']:+.2f} rejected 변화 {rec['rejected_logp_change']:+.2f} ({time.time() - t0:.0f}초)")
    if not SMOKE_TEST:
        model.save_pretrained(run_dir / f"adapter_epoch{ep}", safe_serialization=True)
        print(f"에폭 {ep} 어댑터를 드라이브에 저장했습니다")
sec = (time.time() - t0) / max(1, seen)
print(f"쌍당 {sec:.0f}초, 최대 VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
if SMOKE_TEST:
    print(f"→ 본 학습 예상 약 {sec * len(feats) * EPOCHS / 60:.0f}분 ({len(feats)}쌍 × {EPOCHS}에폭). 괜찮으면 SMOKE_TEST=False로 바꿔 이 셀부터 다시 실행하세요(주의: 시험 실행으로 가중치가 몇 번 바뀌었으니, 안전하게 하려면 런타임 → 세션 다시 시작 후 2번부터).")
    raise SystemExit("시험 실행 끝(저장 안 함)")
adapter_dir = run_dir / "adapter"
model.save_pretrained(adapter_dir, safe_serialization=True); tokenizer.save_pretrained(adapter_dir)
json.dump(log, open(f"{OUT}/dpo_log_v3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("어댑터", adapter_dir)'''

CHECK_CELL = r'''# 형식 점검(평가 아님): 학습 쌍 3개의 프롬프트에 답하게 해서 [답변]/[출처] 형식과 거절·답변 행동이 유지되는지만 본다
FastLanguageModel.for_inference(model); model.eval()
def answer_prefix(prefix):
    ids = torch.tensor([prefix], device="cuda")
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **generation, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True).strip()
for t in ("R1", "R2", "R4"):
    f = next(f for f in feats if f["type"].startswith(t))
    print(f"[{f['id']} {t}] 모델:", answer_prefix(f["prefix"])[:200]); print("   chosen:", tokenizer.decode(f["chosen"][:-1])[:200], "\n")'''

LOG_CELL = r'''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
xs = [r["step"] for r in log]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(xs, [r["loss"] for r in log]); ax[0].set_title("손실"); ax[0].set_xlabel("step")
ax[1].plot(xs, [r["acc"] for r in log], label="선호 정확도"); ax[1].plot(xs, [r["margin"] for r in log], label="마진"); ax[1].legend(); ax[1].set_xlabel("step")
plt.tight_layout(); plt.savefig(f"{OUT}/dpo_curve_v3.png", dpi=120)
print("마지막 스텝 손실", round(log[-1]["loss"], 3), "/ 선호 정확도", round(log[-1]["acc"], 2), "/ chosen 변화", round(log[-1]["chosen_logp_change"], 2), "/ rejected 변화", round(log[-1]["rejected_logp_change"], 2))'''

cells = [
 md("""# KoRAG 행정 DPO v3 학습 노트북
SFT 어댑터에서 출발해 선호쌍으로 DPO를 합니다. 순서: 설치 → 모델 → 파일 올리기 → 쌍 준비 → **SFT 가중치 넣기** → **기준 계산** → **시험 실행** → 본 학습 → 형식 점검 → 보관.

- 기준 모델은 **SFT 어댑터 그대로**입니다(학습 전에 기준 로그확률을 한 번 계산해 저장). 프롬프트·형식은 SFT와 같습니다.
- 학습 문서에서 만든 선호쌍만 씁니다. 개발·최종 문서는 쓰지 않았습니다.
- GPU는 **L4 또는 A100**. 평가는 평가 노트북(`korag_v3_eval_run.ipynb`)에서 `TAG="dpo"`, `ADAPTER_ZIP="adapter_korag_v3_dpo.zip"`으로 합니다.
- 토큰이나 비밀번호는 넣지 않습니다.
- **이 노트북은 Colab에서 아직 돌려 보지 않았습니다.** 5번 셀 출력(못 넣은 LoRA 키 0개), 6번 셀 출력(chosen 토큰당 손실이 작은 값), 시험 실행의 첫 손실(약 0.69 근처)이 모두 맞는지 먼저 확인하세요."""),
 md("## 1. 패키지 설치 (끝나면 런타임 → 세션 다시 시작)"), code(src(2)),
 md("## 2. 기본 모델 불러오기 (MAX_LENGTH = 4096)"), code(LOAD),
 md("## 3. 선호쌍과 SFT 어댑터 올리기\n`dpo_pairs_v3.jsonl`과 `adapter_korag_v3.zip` 두 파일을 올립니다."), code(DATA_CELL),
 md("## 4. 프롬프트·토큰 준비\n시스템 문구가 SFT와 같은지, 입력+답변이 4,096토큰 안인지 확인합니다."), code(PROMPT_CELL),
 md("## 5. SFT 어댑터 가중치 넣기\nSFT 때와 같은 방식으로 LoRA를 만들고 SFT 가중치를 그대로 넣습니다. **못 넣은 LoRA 키가 0개**여야 합니다."), code(ATTACH_CELL),
 md("## 6. 기준 로그확률 계산(기준 = SFT)\n쌍마다 chosen/rejected의 로그확률을 학습 전에 한 번 계산해 둡니다. 약 10분 걸릴 수 있습니다."), code(REF_CELL),
 md("""## 7. DPO 학습
**처음에는 `SMOKE_TEST = True`**(2쌍)로 시간과 메모리를 잽니다. 첫 손실이 약 0.69+보조손실(0.0x) 근처면 기준이 제대로 잡힌 것입니다. 괜찮으면 **런타임 → 세션 다시 시작 후 2번부터 6번까지 다시 실행**하고 `SMOKE_TEST = False`로 바꿔 본 학습을 합니다.
- 설정: β=0.1, 학습률 2e-5, 2에폭, 쌍 4개마다 가중치 갱신. 에폭이 끝날 때마다 어댑터를 구글 드라이브(`MyDrive/kant_korag_v3_dpo/run1`)에 저장합니다."""),
 code(TRAIN_CELL),
 md("### 학습 곡선 저장"), code(LOG_CELL),
 md("## 8. 형식 점검\n평가가 아니라 형식과 거절·답변 행동이 유지되는지만 봅니다."), code(CHECK_CELL),
 md("## 9. 결과 보관\n어댑터와 로그를 내려받으세요."),
 code('''import shutil
shutil.make_archive("/content/adapter_korag_v3_dpo", "zip", str(adapter_dir))
shutil.make_archive("/content/dpo_out_korag_v3", "zip", OUT)
print("받을 파일: /content/adapter_korag_v3_dpo.zip, /content/dpo_out_korag_v3.zip")
try:
    from google.colab import files
    files.download("/content/adapter_korag_v3_dpo.zip"); files.download("/content/dpo_out_korag_v3.zip")
except Exception as e:
    print("자동 다운로드 실패. 왼쪽 파일 탐색기에서 직접 받으세요.", e)'''),
]
for i, c in enumerate(cells): c["id"] = f"d{i:02d}"
nb = json.load(open(ORIG, encoding="utf-8")); nb["cells"] = cells
path = "korag_v3/colab/korag_v3_dpo_run.ipynb"
json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("셀", len(cells), "/ 크기 KB", os.path.getsize(path) // 1024)
