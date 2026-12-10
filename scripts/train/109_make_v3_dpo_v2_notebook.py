"""DPO v2 노트북: 107이 만든 korag_v3_dpo_run.ipynb에서 쌍 파일과 학습 설정만 바꿔 korag_v3_dpo_run_v2.ipynb로 저장.
바꾼 것: 선호쌍 dpo_pairs_v3b.jsonl, 학습률 5e-6, 1에폭, β 0.3, 저장 폴더 run2, 결과 파일 이름 *_dpo2."""
import json
nb = json.load(open("korag_v3/colab/korag_v3_dpo_run.ipynb", encoding="utf-8"))
REPL = [
 ('DPO_FILE = "dpo_pairs_v3.jsonl"', 'DPO_FILE = "dpo_pairs_v3b.jsonl"'),
 ("BETA, LR, EPOCHS, ACCUM, SFT_COEF, SEED = 0.1, 2e-5, 2, 4, 0.1, 42", "BETA, LR, EPOCHS, ACCUM, SFT_COEF, SEED = 0.3, 5e-6, 1, 4, 0.1, 42"),
 ("kant_korag_v3_dpo/run1", "kant_korag_v3_dpo/run2"),
 ("/content/adapter_korag_v3_dpo", "/content/adapter_korag_v3_dpo2"),
 ("/content/dpo_out_korag_v3", "/content/dpo_out_korag_v3_dpo2"),
 ("dpo_log_v3.json", "dpo_log_v3_dpo2.json"),
 ("dpo_curve_v3.png", "dpo_curve_v3_dpo2.png"),
 ("adapter_korag_v3_dpo.zip", "adapter_korag_v3_dpo2.zip"),
 ("dpo_out_korag_v3.zip", "dpo_out_korag_v3_dpo2.zip"),
]
cnt = 0
for c in nb["cells"]:
    s = "".join(c["source"]); t = s
    for a, b in REPL: t = t.replace(a, b)
    if t != s: cnt += 1; c["source"] = t.splitlines(True)
nb["cells"][0]["source"] = ("# KoRAG 행정 DPO v2 학습 노트북 (v3b 선호쌍)\n"
 "첫 번째 DPO(`korag_v3_dpo_run.ipynb`)에서 **선호쌍과 학습 설정만** 바꾼 판입니다: 쌍 `dpo_pairs_v3b.jsonl`(82쌍, rejected를 정답에서 한 곳만 바꾼 문장으로, 길이 맞춤), 학습률 5e-6, **1에폭**, β 0.3.\n"
 "- 올릴 파일: `dpo_pairs_v3b.jsonl`, `adapter_korag_v3.zip`(SFT 어댑터, 첫 DPO와 같은 출발점).\n"
 "- 순서와 확인 방법은 첫 DPO와 같습니다(5번 못 넣은 LoRA 키 0개, 6번 chosen 손실이 작은 값, 시험 실행 첫 손실 약 0.69). 시험 실행 뒤에는 세션을 다시 시작하세요.\n"
 "- 끝나면 `adapter_korag_v3_dpo2.zip`을 평가 노트북에서 `TAG=\"dpo2\"`로 평가합니다.\n").splitlines(True)
json.dump(nb, open("korag_v3/colab/korag_v3_dpo_run_v2.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("바꾼 셀", cnt)
