# KoRAG 행정 RAG 서비스 (FastAPI)

질문만 입력하면 검색(BM25 + KURE-v1 하이브리드, LangChain 검색기)으로 지문을 찾고, 팀 모델 Endpoint(vLLM)에 질문과 지문을 보내 답변과 출처를 돌려줍니다.
설계와 실험 근거는 `../docs/project-report.md` 48장.

## 폴더 구성 (`korag_v3/` 안에 필요한 것이 모두 있습니다)
| 위치 | 내용 |
|---|---|
| `service/app.py` | FastAPI 서버(`/` 질문 화면, `/ask` 질문 API, `/answer` 지문 직접 입력 API) |
| `service/configs/hybrid_v3.json` | 서비스 설정(검색기, 입력 3,712토큰, 프롬프트 v3, 모델 호출). `hybrid_v3_langfuse.json`은 Langfuse 기록을 켠 것 |
| `rag-pipeline/rag/` | 검색기, LangChain 어댑터(`langchain_retriever.py`), 출처 찾기(`citation.py`), Langfuse(`tracing_langfuse.py`), 프롬프트(`prompts.py`) |
| `data/source/corpus_pages.jsonl` | 검색 대상 문서(PDF를 쪽 단위로 뽑은 본문) |
| `data/results/common/emb_kure.npy` | 쪽 임베딩 캐시(없으면 처음 실행 때 GPU로 다시 계산) |

## 실행
1. `service/.env.example`을 `service/.env`로 복사해 값을 채웁니다(`HF_ENDPOINT_URL`, `HF_TOKEN`, `SERVICE_MODEL`, Langfuse 키). **`.env`는 올리지 않습니다.**
2. `korag_v3/service` 폴더에서 실행합니다. 임베딩 검색에는 torch와 sentence-transformers가 필요합니다(GPU용 torch는 아래 `--index`로 받습니다).

```powershell
$env:RAG_CONFIG = "configs/hybrid_v3.json"      # Langfuse를 켜려면 configs/hybrid_v3_langfuse.json
uv run --locked --with sentence-transformers --with torch --with numpy --with langfuse --index https://download.pytorch.org/whl/cu128 uvicorn app:app --host 127.0.0.1 --port 8000 --env-file .env
```
브라우저에서 `http://127.0.0.1:8000/`를 열어 질문하면 답변, [출처], [후보], 모델·처리 시간이 보입니다.

## 화면의 [출처]와 [후보]
- **[출처]**: 코드가 답변의 숫자·구절을 입력에 들어간 쪽과 대조해 찾은 쪽. **모델이 쓴 `[출처]` 줄은 쓰지 않습니다**(보고서 46장).
- **[후보]**: 입력에 들어갔지만 [출처]에 없는 쪽.
- 못 찾으면 [출처]에 "후보 중 특정하지 못함"(답변한 경우) 또는 "없음 (지문에서 확인할 수 없는 질문)"(거절한 경우)이 나옵니다.

## 시험
```powershell
cd ../rag-pipeline
uv run python -m unittest discover -s tests
```

## 알려진 한계
팀 모델 Endpoint 호출과 Langfuse 기록은 배포 전이라 실제로 확인하지 못했습니다(보고서 48.7). `rag-pipeline/rag/experiment.py` 등 옛 실험 코드는 프로젝트 루트(`korag/`, `experiments/`) 구조를 가정하므로 이 폴더만으로는 실행되지 않습니다.
