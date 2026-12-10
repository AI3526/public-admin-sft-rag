"""v3 평가 노트북 생성: 모델(기본 또는 SFT 어댑터)이 개발 27 + 개발 엣지 58에 답한다. 같은 노트북으로 기본 모델과 SFT를 모두 돌린다(ADAPTER_ZIP만 다름).
입력 파일: dev_v3_inputs.jsonl, dev_v3_edge_inputs.jsonl (korag_v3/scripts/dev/107_make_v3_eval_inputs.py가 만듦). 잠금 뒤에 만든 입력만 쓴다.
사용(프로젝트 폴더에서): uv run python korag_v3/scripts/dev/108_make_v3_eval_notebook.py"""
import json, os
ORIG = "finance/reference/kant-unsloth-finance-sft.ipynb"
orig = json.load(open(ORIG, encoding="utf-8"))["cells"]
src = lambda i: "".join(orig[i]["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(True)}
LOAD = src(4).replace("MAX_LENGTH = 2048", "MAX_LENGTH = 4096     # v3: 입력 최대 3,712 + 출력 384")
assert "MAX_LENGTH = 4096" in LOAD

CFG = r'''# ★ 실행 전에 이 두 줄만 정하세요
TAG = "base"            # 기본 모델은 "base", SFT는 "sft" (결과 파일 이름에 붙음)
ADAPTER_ZIP = None      # SFT/DPO 어댑터를 쓰려면 올린 압축 파일 이름(예: "adapter_korag_v3.zip"), 기본 모델이면 None
print("TAG =", TAG, "/ ADAPTER_ZIP =", ADAPTER_ZIP)'''

DATA_CELL = r'''import json, os, zipfile
FILES = {"dev": "dev_v3_inputs.jsonl", "dev_edge": "dev_v3_edge_inputs.jsonl"}
def find(name):
    for d in ("/content", "/content/upload", "."):
        if os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
need = list(FILES.values()) + ([ADAPTER_ZIP] if ADAPTER_ZIP else [])
if any(find(n) is None for n in need):
    from google.colab import files
    files.upload()       # 필요한 파일을 함께 올리세요
    for n in need: assert find(n), n + " 파일이 없습니다"
DATA = {k: [json.loads(l) for l in open(find(n), encoding="utf-8") if l.strip()] for k, n in FILES.items()}
print({k: len(v) for k, v in DATA.items()})
if ADAPTER_ZIP:
    adapter_dir = "/content/adapter_eval"; zipfile.ZipFile(find(ADAPTER_ZIP)).extractall(adapter_dir)
    print("어댑터", os.listdir(adapter_dir))'''

LOADER = r'''# SFT/DPO 어댑터가 있으면 기본 모델 위에 붙인다(기본 모델 리비전은 위에서 고정해 불러옴)
if ADAPTER_ZIP:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_dir)
    print("어댑터를 붙였습니다:", ADAPTER_ZIP)
else:
    print("기본 모델로 답합니다(어댑터 없음)")'''

PROMPT_CELL = r'''import os, json, torch
SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 답하세요. 질문이 묻는 내용을 빠짐없이, 불필요한 설명 없이 쓰세요. 지문에 답이 있으면 답하고, 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. 수치·계획·전망처럼 문서나 연도에 따라 값이 달라지는 내용은 어느 문서(연도) 기준인지 함께 밝히세요. 설명이나 정의처럼 기준이 필요 없는 내용은 밝히지 않아도 됩니다. 아래 형식으로 답하세요.\n"
          "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")
template_kwargs = {"enable_thinking": False}
generation = {"max_new_tokens": 384, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
OUT = "/content/out"; os.makedirs(OUT, exist_ok=True)
user_text = lambda row: f"지문:\n{row['context']}\n\n질문:\n{row['question']}"      # context에 [문서N] 머리글이 이미 붙어 있음

def prompt_ids(row):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(row)}]
    return tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **template_kwargs)

for name in DATA:
    longest = max(len(prompt_ids(r)) for r in DATA[name])
    print(name, "가장 긴 입력 토큰", longest)
    assert longest + generation["max_new_tokens"] <= MAX_LENGTH, name + ": 입력 + 출력이 4,096토큰을 넘는 문항이 있습니다"

def answer_once(net, row):
    ids = torch.tensor([prompt_ids(row)], device=net.device)
    with torch.inference_mode():
        out = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **generation,
                           eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True).strip()

def run_set(net, name, tag):
    FastLanguageModel.for_inference(net); net.eval()
    results = []
    for i, row in enumerate(DATA[name], 1):
        results.append({"row_id": row["row_id"], "question": row["question"], "answer": answer_once(net, row), "input_tokens": len(prompt_ids(row))})
        print(f"[{tag} {name}] {i}/{len(DATA[name])} {row['row_id']}")
    path = f"{OUT}/{tag}_{name}.json"
    json.dump({"tag": tag, "set": name, "generation": generation, "system": SYSTEM, "results": results}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장", path); return results'''

cells = [
 md("""# KoRAG 행정 v3 평가 노트북 (개발 27 + 개발 엣지 58)
**기본 모델과 SFT(또는 DPO)를 같은 노트북으로 돌립니다.** 같은 지시문, 같은 지문, 같은 순서, 같은 생성 설정(탐욕 디코딩, 최대 384토큰).

- 처음에는 `TAG="base"`, `ADAPTER_ZIP=None`으로 기본 모델 답변을 만듭니다.
- 학습이 끝난 뒤 새 세션에서 `TAG="sft"`, `ADAPTER_ZIP="adapter_korag_v3.zip"`으로 다시 돌립니다.
- 입력은 문항을 **잠근 뒤** 만든 파일(`dev_v3_inputs.jsonl`, `dev_v3_edge_inputs.jsonl`)만 씁니다.
- GPU는 L4 또는 A100(T4 불가). 토큰·비밀번호는 넣지 않습니다. 최종 문항은 여기서 돌리지 않습니다."""),
 md("## 1. 패키지 설치 (끝나면 런타임 → 세션 다시 시작)"), code(src(2)),
 md("## 2. 기본 모델 불러오기 (MAX_LENGTH = 4096)"), code(LOAD),
 md("## 3. 설정(★)"), code(CFG),
 md("## 4. 파일 불러오기\n`dev_v3_inputs.jsonl`, `dev_v3_edge_inputs.jsonl`과(SFT 때) 어댑터 압축 파일을 올립니다."), code(DATA_CELL),
 md("## 5. 어댑터 붙이기"), code(LOADER),
 md("## 6. 공통 프롬프트와 답변 함수\n입력+출력이 4,096토큰을 넘는 문항이 있으면 멈춥니다."), code(PROMPT_CELL),
 md("## 7. 답변 만들기 (개발 → 엣지)\n약 85개 문항. 중간에 끊기면 7번만 다시 실행하면 처음부터 다시 만듭니다."),
 code(r'''res_dev = run_set(model, "dev", TAG)
res_edge = run_set(model, "dev_edge", TAG)
for r in res_edge[:3]: print(r["row_id"], r["question"], "\n ->", r["answer"], "\n")'''),
 md("## 8. 결과 보관\n`/content/out`의 JSON을 내 PC로 내려받으세요. 런타임이 끝나면 사라집니다."),
 code('''import shutil
shutil.make_archive(f"/content/answers_{TAG}_v3", "zip", OUT)
print(f"받을 파일: /content/answers_{TAG}_v3.zip")
try:
    from google.colab import files
    files.download(f"/content/answers_{TAG}_v3.zip")
except Exception as e:
    print("자동 다운로드 실패. 왼쪽 파일 탐색기에서 직접 받으세요.", e)'''),
]
for i, c in enumerate(cells): c["id"] = f"e{i:02d}"
nb = json.load(open(ORIG, encoding="utf-8")); nb["cells"] = cells
path = "korag_v3/colab/korag_v3_eval_run.ipynb"
json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("셀", len(cells), "/ 크기 KB", os.path.getsize(path) // 1024)
