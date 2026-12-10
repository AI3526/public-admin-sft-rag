# rag/ — 데이터셋을 바꿔도 유지되는 RAG 뼈대

## 큰 그림
```
질문 → [검색기] → [문맥 만들기] → [프롬프트] → [모델 호출] → 답변 + 출처     (+ 단계마다 Langfuse 기록)
         ↑ 색인 ← [조각내기] ← [어댑터: 데이터셋마다 새로 씀]
```
지금 구현된 것(2026-12-02): 어댑터(finance, korag_admin) · 조각내기 · 검색기(BM25, 하이브리드 RRF) · 문맥 만들기 · 프롬프트 버전 · 생성기(vLLM Endpoint, 가짜) · 답변 해석 · 트레이서 자리 · 서비스 본체(service.py) · 검색 평가 · 실험 기록 · FastAPI `/ask`.
앞으로 추가: 벡터(dense) 검색기와 Qdrant, Langfuse 트레이서(tracing_langfuse.py), 프롬프트 v2.

## 폴더
| 위치 | 역할 | 데이터셋 바꾸면 |
|---|---|---|
| `schema.py` | 공통 데이터 모양(Document, Chunk, Query, Hit) | 그대로 |
| `adapters/` | 원본 → 공통 모양 (창고 문서, 평가 질문과 정답 문서 ID) | **새 어댑터 파일 1개 추가** |
| `chunking.py` | 조각내기(whole / fixed / paragraph) | 설정값만 |
| `retrievers/` | 검색기(BM25 구현됨). 같은 모양이라 설정으로 교체 | 그대로 |
| `prompts.py` | 프롬프트 버전(v1=D43 문구). 버전 이름으로 고름 | 버전 추가 |
| `context.py` | 검색 조각 → 모델 입력 지문(입력 토큰 한도, 쪽 수 제한, 머리글 `[문서N] 파일명 (N쪽)`), 토큰 세기 교체 | 그대로 |
| `generators/` | 모델 호출(vLLM Endpoint, 시험용 가짜). 같은 모양이라 설정으로 교체 | 그대로 |
| `answer_parser.py` | `[답변]/[출처]` 해석 → 상태(answered/abstained)·출처 목록 | 그대로 |
| `tracing.py` | 관측 자리(Null, 메모리, 이후 Langfuse). 요청=Trace, 단계=Span | 그대로 |
| `service.py` | 위 부품을 이어 붙인 RAG 서비스 본체(설정 파일 `service/*.json`로 조립) | 그대로 |
| `evaluation.py` | 검색 평가(hit@k, MRR) | 그대로 |
| `registry.py` | 실험 기록 저장(폴더 + registry.csv) | 그대로 |
| `experiment.py` | 실험 실행 명령 | 그대로 |
| `../experiments/configs/<데이터셋>/<종류>/*.json` | 실험 설정 파일 | **설정 파일만 새로 작성** |

## 더 읽을 문서
- 청크 메타데이터, 검색 지표 정의, Langfuse 기록 항목: [`../docs/chunk-metadata.md`](../docs/chunk-metadata.md)

## 규칙(과제 평가 기준과 연결)
- 창고에는 제목·본문·출처만 넣는다. 질문과 참고 답변은 넣지 않는다(`Query`에는 참고 답변 필드가 아예 없다).
- 튜닝은 개발(dev)로만 한다. 최종(final)은 `--allow-final`을 줘야 실행되며, 설정을 고정한 뒤 한 번만 돌린다.
- 시도한 설정은 전부 기록에 남는다. 좋은 것만 골라 보고하지 않는다.

## 실험 실행과 결과 확인 (rag-pipeline 폴더에서)
```
uv run python -m rag.experiment retrieval --config ../experiments/configs/finance/retrieval/bm25_char23_title.json
uv run python -m rag.experiment report --dataset finance --kind retrieval
```
결과는 `experiments/runs/<데이터셋>/<종류>/<run_id>/`(config.json, metrics.json, items.jsonl)와 `experiments/registry.csv`(전체 목록)에 쌓인다.
`kind`는 retrieval(검색), prompt(프롬프트), context(문맥 구성), e2e(검색+모델 전체) 등으로 구분한다.

## 새 데이터셋을 붙일 때(예: KoRAG 법률)
1. `adapters/korag_law.py`에 `DatasetAdapter`를 구현: `documents()`(PDF 쪽 단위 본문, 출처, 쪽), `queries(split)`(질문과 정답 문서 ID).
2. `adapters/__init__.py`의 `REGISTRY`에 이름 추가.
3. `experiments/configs/korag_law/retrieval/*.json` 작성(조각내기는 `paragraph` 또는 `fixed`).
끝. 검색기, 평가, 기록은 그대로 쓴다.

## 새 검색기를 붙일 때(예: 벡터)
`retrievers/vector.py`에 `Retriever`(build, retrieve, describe)를 구현하고 `retrievers/__init__.py`의 `REGISTRY`에 이름 추가. 설정 파일의 `retriever.type`만 바꾸면 된다.

## 서비스(FastAPI `/ask`) 조립과 부품 교체
설정 파일 하나로 조립한다: `experiments/configs/korag_admin/service/bm25_v1.json`
```
{ "retriever": {...}, "retrieve_k": 5, "context": {...}, "prompt": {"version": "v1"}, "generator": {...}, "tracer": {"type": "null"} }
```
| 바꾸고 싶은 것 | 설정에서 바꾸는 곳 |
|---|---|
| BM25 → 하이브리드 | `retriever`를 `{"type": "hybrid", "retrievers": [{...bm25...}, {...dense...}], "rrf_k": 60}`로 (dense는 검색기를 추가하면 같은 방식) |
| 새 검색기(벡터 등) | `retrievers/`에 `Retriever` 모양 클래스를 만들고 `retrievers/__init__.py`의 `REGISTRY`에 이름 추가 |
| 프롬프트 v2 | `prompts.py`의 `PROMPTS`에 추가하고 `"prompt": {"version": "v2"}` |
| 모델(기본, 팀 모델) | 환경변수 `SERVICE_MODEL`(코드 수정 없음). Endpoint 주소·키는 `.env` |
| 쪽 수·입력 한도·토큰 세기 | `context.max_pages`, `context.max_input_tokens`, `context.counter` |
| Langfuse | `"tracer": {"type": "langfuse"}`(2단계에서 `tracing_langfuse.py` 추가) |
실행: `student-fastapi/.env`에 `RAG_CONFIG=../experiments/configs/korag_admin/service/bm25_v1.json`을 넣고 서버를 켠 뒤 `POST /ask {"question": "..."}`.
시험(네트워크 없음): `rag-pipeline`에서 `uv run python -m unittest discover -s tests`, `student-fastapi`에서 `uv run --locked python -m unittest test_app`.
금융 어댑터는 parquet을 읽어서 `uv run --extra finance …`로 실행한다(서비스·KoRAG에는 필요 없음).
