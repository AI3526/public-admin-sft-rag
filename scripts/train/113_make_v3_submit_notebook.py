"""Hub 제출·복원 노트북과 복원용 비교 JSON 만들기(SFT 3에폭 어댑터).
- 복원 비교 JSON: korag_v3/colab/upload/comparison_korag_v3.json = 개발 문항 dv3-01의 질문·지문·입력 토큰 수·SFT 3에폭 답변(평가 때 만든 답).
- 노트북: korag_v3/colab/korag_v3_submit_run.ipynb. 1부(어댑터 올리기, GPU 불필요)와 2부(새 Colab에서 복원)로 나뉜다.
실행(프로젝트 폴더에서): uv run python -X utf8 korag_v3/scripts/train/113_make_v3_submit_notebook.py"""
import json
SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 답하세요. 질문이 묻는 내용을 빠짐없이, 불필요한 설명 없이 쓰세요. 지문에 답이 있으면 답하고, 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. 수치·계획·전망처럼 문서나 연도에 따라 값이 달라지는 내용은 어느 문서(연도) 기준인지 함께 밝히세요. 설명이나 정의처럼 기준이 필요 없는 내용은 밝히지 않아도 됩니다. 아래 형식으로 답하세요.\n"
          "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")
RID = "dv3-01"
row = next(json.loads(l) for l in open("korag_v3/colab/upload/dev_v3_inputs.jsonl", encoding="utf-8") if json.loads(l)["row_id"] == RID)
res = next(r for r in json.load(open("korag_v3/data/results/dev/colab_out/sft_v3/sft_dev.json", encoding="utf-8"))["results"] if r["row_id"] == RID)
rec = {"source": "korag_v3 개발 문항 " + RID, "model": "SFT 3에폭 어댑터(adapter_korag_v3)", "question": row["question"], "context": row["context"],
       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"지문:\n{row['context']}\n\n질문:\n{row['question']}"}],
       "template_kwargs": {"enable_thinking": False, "add_generation_prompt": True}, "input_tokens": res["input_tokens"],
       "generation": {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None},
       "sft": res["answer"], "note": "sft 답변은 평가 노트북(TAG=sft)에서 만든 것. 학습 세션이 아니라 평가 세션 기록."}
json.dump(rec, open("korag_v3/colab/upload/comparison_korag_v3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}
cells = [
md("""# KoRAG 행정 v3: Hub 제출과 새 Colab 복원 (SFT 3에폭)
**1부(어댑터 올리기)**: GPU가 필요 없습니다. 올릴 파일: `adapter_korag_v3.zip`(SFT 3에폭 어댑터, 학습 노트북이 내려준 파일).
**2부(새 Colab에서 복원)**: **새 세션, L4 GPU**에서 실행합니다. 올릴 파일: `comparison_korag_v3.json`.
- Colab 왼쪽 열쇠 아이콘에 `HF_UPLOAD_TOKEN`(튜터가 전달한 팀 업로드 토큰)을 저장하고 이 노트북의 액세스를 켜세요. **토큰 값은 이 노트북이나 출력에 쓰지 않습니다.**
- 1부 끝에 나오는 **40자리 제출 SHA**를 복사해 두세요. 튜터 배포 요청과 2부에 씁니다."""),
md("## 1부-1. 설정(★ 팀 번호와 브랜치를 바꾸세요)"),
code('''from google.colab import userdata
from huggingface_hub import HfApi
repo = "aicampusLLM/team07"        # 7팀 저장소
branch = "korag-v3-sft3ep"         # ★ 내 실험 브랜치 이름
ADAPTER_ZIP = "adapter_korag_v3.zip"
api = HfApi(token=userdata.get("HF_UPLOAD_TOKEN"))
print(repo, branch)'''),
md("## 1부-2. 어댑터 올리기 → 압축 풀기 → 파일 확인"),
code('''import os, zipfile, json
from pathlib import Path
from google.colab import files
if not os.path.exists(ADAPTER_ZIP):
    files.upload()                 # adapter_korag_v3.zip 선택
folder = Path("/content/submit"); folder.mkdir(exist_ok=True)
zipfile.ZipFile(ADAPTER_ZIP).extractall(folder)
found = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
required = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "chat_template.jinja"}
if missing := required - found:
    raise ValueError(f"수업용 제출 파일을 확인하세요: {sorted(missing)}")
cfg = json.load(open(folder / "adapter_config.json", encoding="utf-8"))
print("기본 모델", cfg.get("base_model_name_or_path"), "/ r =", cfg.get("r"), "/ alpha =", cfg.get("lora_alpha"))
assert cfg.get("r") == 16 and cfg.get("lora_alpha") == 32, "LoRA r=16, alpha=32가 아닙니다"
print(*sorted(found), sep="\\n")'''),
md("## 1부-3. 브랜치 만들기(처음 한 번만) → 한 커밋으로 올리기"),
code('''if branch == "main":
    raise ValueError("개인 실험 브랜치 이름을 입력하세요.")
try:
    api.create_branch(repo_id=repo, branch=branch, revision="main"); print("생성한 브랜치", branch)
except Exception as e:
    print("브랜치를 만들지 못했거나 이미 있습니다:", type(e).__name__)   # 이미 있으면 이어서 올립니다'''),
code('''head = api.model_info(repo_id=repo, revision=branch).sha
commit = api.upload_folder(repo_id=repo, revision=branch, parent_commit=head, folder_path=str(folder),
                           commit_message=f"Upload {branch} adapter and tokenizer")
remote = set(api.list_repo_files(repo_id=repo, revision=commit.oid))
if found - remote:
    raise RuntimeError(f"다시 확인할 파일: {sorted(found - remote)}")
print(f"저장한 파일 {len(found)}개 확인")
print("제출 SHA", commit.oid)
print("제출 링크", f"https://huggingface.co/{repo}/tree/{commit.oid}")'''),
md("""---
# 2부. 새 Colab에서 제출본으로 답변 한 건 복원 (새 세션, L4)
아래는 **새 Colab 세션**에서 실행합니다. 1~2번 셀을 실행하고 세션을 다시 시작한 뒤 3번부터 이어 가세요."""),
md("## 2부-1. 패키지 설치 (끝나면 런타임 → 세션 다시 시작)"),
code('''import subprocess, sys
from importlib.metadata import version
print("Python", sys.version.split()[0], "/ PyTorch", version("torch"))
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
pip = [sys.executable, "-m", "pip", "install", "--quiet"]
subprocess.run(pip + ["huggingface_hub==0.36.2", "transformers==4.57.6", "datasets==4.3.0",
    "tokenizers==0.22.2", "safetensors==0.8.0", "sentencepiece==0.2.2", "protobuf==6.33.6"], check=True)
subprocess.run(pip + ["--no-deps", "unsloth==2026.11.6", "unsloth_zoo==2026.11.6", "peft==0.21.2",
    "trl==0.22.2", "bitsandbytes==0.50.2", "accelerate==1.15.0", "torchao==0.18.0"], check=True)
print("설치 완료. 세션을 다시 시작한 뒤 다음 셀로 이동하세요.")'''),
md("## 2부-2. 제출 SHA로 어댑터와 토크나이저 받기(★ SHA를 붙여 넣으세요)"),
code('''from google.colab import userdata
from huggingface_hub import snapshot_download
repo = "aicampusLLM/team07"          # 1부와 같은 저장소
sha = "여기에_복사한_40자리_제출_SHA"   # ★ 1부 출력의 제출 SHA
assert len(sha) == 40, "40자리 SHA 전체를 붙여 넣으세요"
adapter_dir = snapshot_download(repo_id=repo, revision=sha, token=userdata.get("HF_UPLOAD_TOKEN"))
print("받은 곳", adapter_dir)'''),
md("## 2부-3. 기본 모델에 어댑터 붙이기 (MAX_LENGTH 4,096: 학습·평가와 같음)"),
code('''from unsloth import FastLanguageModel
import torch
from peft import PeftModel
from transformers import AutoTokenizer
base, _ = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-14B-unsloth-bnb-4bit", revision="46105e245750aad3be7fd1d81c21cb03a0e438ed",
    max_seq_length=4096, load_in_4bit=True, dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
model = PeftModel.from_pretrained(base, adapter_dir)
FastLanguageModel.for_inference(model)
print("어댑터를 붙였습니다")'''),
md("## 2부-4. 비교 JSON으로 답변 한 건 복원 (`comparison_korag_v3.json` 선택)"),
code('''import json
from google.colab import files
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("비교 결과 JSON 파일 한 개를 선택하세요.")
record = json.loads(next(iter(uploaded.values())))
messages, template = record["messages"], record.get("template_kwargs", {})
ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=template.get("add_generation_prompt", True),
                                    enable_thinking=template.get("enable_thinking", False), return_tensors="pt").to(model.device)
count = ids.shape[-1]
print("입력 토큰 수 (기록 / 복원)", record["input_tokens"], "/", count)
if count != record["input_tokens"]:
    raise ValueError("입력이 다릅니다. 토크나이저, 채팅 템플릿, 지시문과 원문을 확인하세요.")
settings = {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
settings.update({k: v for k, v in record.get("generation", {}).items() if k in settings})
if count + settings["max_new_tokens"] > 4096:
    raise ValueError("입력과 출력의 합이 4,096토큰을 넘습니다.")
model.eval()
with torch.inference_mode():
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **settings,
                            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
restored = tokenizer.decode(output[0, count:], skip_special_tokens=True).strip()
print("질문", record["question"])
print("기록한 답", record["sft"])
print("새 Colab ", restored)
print("답변 일치", restored == record["sft"])'''),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("korag_v3/colab/korag_v3_submit_run.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", rec["input_tokens"], len(cells))
