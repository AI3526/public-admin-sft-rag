"""최종 평가 노트북: 개발·엣지 평가 노트북(korag_v3_eval_run.ipynb)에서 입력 파일과 결과 이름만 바꿔 korag_v3_final_run.ipynb로 저장한다.
모델 설정·프롬프트·생성 설정은 개발 평가와 똑같다. 기본 모델(TAG=base)과 SFT(TAG=sft)를 각각 한 번씩만 돌린다.
실행(프로젝트 폴더에서): uv run python -X utf8 korag_v3/scripts/final/115_make_v3_final_notebook.py"""
import json
nb = json.load(open("korag_v3/colab/korag_v3_eval_run.ipynb", encoding="utf-8"))
def put(i, new):
    nb["cells"][i]["source"] = new.strip("\n").splitlines(True)
def edit(i, pairs):
    s = "".join(nb["cells"][i]["source"])
    for a, b in pairs:
        assert a in s, (i, a); s = s.replace(a, b)
    put(i, s)
put(0, """# KoRAG 행정 v3 **최종 평가** 노트북 (최종 61문항)
**기본 모델과 SFT 3에폭을 같은 노트북으로 각각 한 번씩** 돌립니다. 같은 지시문, 같은 지문, 같은 순서, 같은 생성 설정(탐욕 디코딩, 최대 384토큰). 개발 평가(`korag_v3_eval_run.ipynb`)와 설정이 같고 입력 파일만 다릅니다.

- 처음에는 `TAG="base"`, `ADAPTER_ZIP=None`으로 기본 모델 답변을 만듭니다.
- 새 세션에서 `TAG="sft"`, `ADAPTER_ZIP="adapter_korag_v3.zip"`으로 SFT 3에폭 답변을 만듭니다.
- 입력은 잠근 최종 61문항에서 만든 `final_v3_inputs.jsonl` 하나입니다.
- **최종 문항은 모델 답변을 본 뒤 바꾸지 않고, 모델마다 한 번만 돌립니다.** 오류가 나서 다시 돌려야 하면 이유를 기록하세요.
- GPU는 L4 또는 A100(T4 불가). 토큰·비밀번호는 넣지 않습니다.""")
edit(7, [("`dev_v3_inputs.jsonl`, `dev_v3_edge_inputs.jsonl`과(SFT 때)", "`final_v3_inputs.jsonl`과(SFT 때)")])
edit(8, [('FILES = {"dev": "dev_v3_inputs.jsonl", "dev_edge": "dev_v3_edge_inputs.jsonl"}', 'FILES = {"final": "final_v3_inputs.jsonl"}')])
put(13, "## 7. 답변 만들기 (최종 61문항)\n약 61개 문항. 중간에 끊기면 7번만 다시 실행하면 처음부터 다시 만듭니다.")
put(14, 'res_final = run_set(model, "final", TAG)\nfor r in res_final[:3]: print(r["row_id"], r["question"], "' + chr(92) + 'n ->", r["answer"], "' + chr(92) + 'n")')
edit(16, [("answers_{TAG}_v3", "answers_{TAG}_final_v3")])
json.dump(nb, open("korag_v3/colab/korag_v3_final_run.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(nb["cells"]))
