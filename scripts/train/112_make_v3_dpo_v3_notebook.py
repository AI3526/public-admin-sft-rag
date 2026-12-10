"""DPO 3차 노트북: korag_v3_dpo_run_v2.ipynb에서 쌍 파일과 출발 어댑터만 바꿔 korag_v3_dpo_run_v3.ipynb로 저장.
바꾼 것: 선호쌍 dpo_pairs_v3c.jsonl(64쌍), **출발 어댑터 adapter_korag_v3_dpo2.zip(DPO v2)**, 기준(reference)도 그 어댑터, 저장 폴더 run3, 결과 이름 *_dpo3. 학습 설정(β 0.3, 학습률 5e-6, 1에폭, 보조 손실 0.1)은 v2와 같다(D69)."""
import json
nb = json.load(open("korag_v3/colab/korag_v3_dpo_run_v2.ipynb", encoding="utf-8"))
REPL = [
 ('DPO_FILE = "dpo_pairs_v3b.jsonl"', 'DPO_FILE = "dpo_pairs_v3c.jsonl"'),
 ("kant_korag_v3_dpo/run2", "kant_korag_v3_dpo/run3"),
 ("/content/adapter_korag_v3_dpo2", "/content/adapter_korag_v3_dpo3"),
 ("/content/dpo_out_korag_v3_dpo2", "/content/dpo_out_korag_v3_dpo3"),
 ("dpo_log_v3_dpo2.json", "dpo_log_v3_dpo3.json"),
 ("dpo_curve_v3_dpo2.png", "dpo_curve_v3_dpo3.png"),
 ('ADAPTER_ZIP = "adapter_korag_v3.zip"     # SFT 어댑터(학습 노트북이 내려준 파일)', 'ADAPTER_ZIP = "adapter_korag_v3_dpo2.zip"     # 출발 어댑터 = DPO v2(이 위에서 이어서 학습, 기준도 이 어댑터)'),
 ("# BETA: 기준(SFT)에서", "# BETA: 기준(DPO v2)에서"),
 ("## 3. 선호쌍과 SFT 어댑터 올리기\n`dpo_pairs_v3.jsonl`과 `adapter_korag_v3.zip` 두 파일을 올립니다.", "## 3. 선호쌍과 출발 어댑터(DPO v2) 올리기\n`dpo_pairs_v3c.jsonl`과 `adapter_korag_v3_dpo2.zip` 두 파일을 올립니다."),
 ('for t in ("R1", "R2", "R4"):', 'for t in ("C1", "R1", "P1", "P2", "R4"):'),   # v3c 쌍 종류에는 R2가 없다
 ("- 설정: β=0.1, 학습률 2e-5, 2에폭, 쌍 4개마다 가중치 갱신.", "- 설정: β=0.3, 학습률 5e-6, 1에폭, 쌍 4개마다 가중치 갱신(DPO v2와 같음)."),
]
cnt = 0
for c in nb["cells"]:
    s = "".join(c["source"]); t = s
    for a, b in REPL: t = t.replace(a, b)
    if t != s: cnt += 1; c["source"] = t.splitlines(True)
nb["cells"][0]["source"] = ("# KoRAG 행정 DPO 3차 학습 노트북 (DPO v2 위에서 이어서, D69)\n"
 "DPO v2 어댑터에서 시작해 **새 선호쌍 64개**(`dpo_pairs_v3c.jsonl`: 모순형 20, 과잉 거절 R1 17, 부분 답 형식 12, 거절 유지 R4 15)로 한 번 더 학습합니다. 학습 설정(β 0.3, 학습률 5e-6, 1에폭)은 DPO v2와 같습니다. 기준(reference) 로그확률도 DPO v2 가중치로 학습 전에 한 번 계산합니다.\n"
 "- 올릴 파일: `dpo_pairs_v3c.jsonl`, `adapter_korag_v3_dpo2.zip`(DPO v2 어댑터, 출발점).\n"
 "- 순서와 확인 방법은 이전 DPO와 같습니다(5번 못 넣은 LoRA 키 0개, 6번 chosen 손실이 작은 값, 시험 실행 첫 손실 약 0.69). 시험 실행 뒤에는 세션을 다시 시작하세요.\n"
 "- 끝나면 `adapter_korag_v3_dpo3.zip`을 평가 노트북에서 `TAG=\"dpo3\"`, `ADAPTER_ZIP=\"adapter_korag_v3_dpo3.zip\"`로 평가합니다.\n").splitlines(True)
json.dump(nb, open("korag_v3/colab/korag_v3_dpo_run_v3.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("바꾼 셀", cnt)
