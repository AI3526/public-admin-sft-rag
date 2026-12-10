"""로컬 FastAPI에서 튜터가 배포한 HF Endpoint 호출하기."""
from contextlib import asynccontextmanager
import json
import os
from typing import Annotated
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from rag.generators import GenerationError
from rag.service import RagService

# 공통 프롬프트(D14): 학습 데이터와 Colab 비교 실험에서 쓴 것과 똑같이 맞춘다. 바꾸면 학습 전후 비교가 깨진다.
SYSTEM = "주어진 지문에 근거해 질문에 한국어로 간결하게 답하세요."
# 추가 실험 C용 긴 프롬프트(기본 모델 비교 전용, 서비스 기본값 아님)
SYSTEM_LONG = "주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, 본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."


@asynccontextmanager
async def lifespan(app):
    team_mode = "HF_ENDPOINT_URL" not in os.environ and ("TEAM_API_URL" in os.environ or "TEAM_API_KEY" in os.environ)
    url_key, token_key = ("TEAM_API_URL", "TEAM_API_KEY") if team_mode else ("HF_ENDPOINT_URL", "HF_TOKEN")
    url = os.environ[url_key].rstrip("/")
    parsed = urlparse(url)
    if (parsed.scheme != "https" or not parsed.hostname
            or (not team_mode and not parsed.hostname.endswith(".endpoints.huggingface.cloud"))
            or parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password):
        raise ValueError(f"{url_key}에 튜터가 전달한 HTTPS 기본 주소를 넣으세요.")
    engine = "vllm" if team_mode else os.environ.get("HF_ENGINE", "transformers")
    if engine not in ("transformers", "vllm"):
        raise ValueError("HF_ENGINE은 transformers 또는 vllm이어야 합니다.")
    app.state.endpoint_url, app.state.engine = url, engine
    app.state.team_mode = team_mode
    app.state.model = os.getenv("SERVICE_MODEL", "qwen3-14b-base" if team_mode else "finance-legal-sft")
    token = os.getenv(token_key, "").strip()
    if not token:
        raise ValueError(f".env의 {token_key}에 튜터에게 받은 호출용 토큰을 입력하세요.")
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + token},
        timeout=httpx.Timeout(180, connect=15), follow_redirects=False,
    ) as client:
        app.state.hf = client
        # RAG 서비스(/ask): RAG_CONFIG에 서비스 설정 파일 경로를 넣었을 때만 만든다(검색 창고를 읽느라 몇 초 걸린다).
        # 부품(검색기·프롬프트·생성기·트레이서)은 그 설정 파일에서 고른다. 예: configs/hybrid_v3.json
        app.state.rag = None
        rag_config = os.getenv("RAG_CONFIG", "").strip()
        if rag_config:
            with open(rag_config, encoding="utf-8") as f:
                app.state.rag = RagService.from_config(json.load(f))
        try:
            yield
        finally:
            if app.state.rag is not None:
                await app.state.rag.generator.aclose()


app = FastAPI(title="Public Admin SFT RAG", lifespan=lifespan)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    context: str = Field(min_length=1, max_length=20000, pattern=r"\S")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


@app.post("/answer")
async def answer(question: Question, request: Request):
    url = request.app.state.endpoint_url
    engine = request.app.state.engine
    if engine == "transformers":
        payload = {"inputs": question.model_dump()}
    else:
        url += "/v1/chat/completions"
        user = f"지문:\n{question.context}\n\n질문:\n{question.question}"  # 문서 제목은 넣지 않는다(D14)
        payload = {
            "model": request.app.state.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 256, "temperature": 0, "top_p": 1, "top_k": -1,
            "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0, "seed": 42,
        }
    try:
        response = await request.app.state.hf.post(url, json=payload)
    except httpx.TimeoutException:
        raise HTTPException(504, "모델 응답 시간이 초과되었습니다.") from None
    except httpx.HTTPError:
        raise HTTPException(502, "모델 서버에 연결하지 못했습니다.") from None
    if response.status_code == 409:
        raise HTTPException(409, "팀 모델이 준비되면 사용할 수 있습니다. 기본 모델로 먼저 호출하세요.")
    if response.status_code == 403:
        detail = ("팀 호출 키와 선택한 모델명을 확인하세요." if request.app.state.team_mode
                  else "운영 계정에서 발급한 토큰에 Endpoint 호출 권한이 있는지 확인하세요.")
        raise HTTPException(403, detail)
    if response.status_code in (429, 503):
        raise HTTPException(503, "모델 서버가 준비 중이거나 사용 중입니다. 튜터에게 상태를 확인하세요.")
    if response.status_code in (400, 413, 422):
        raise HTTPException(400, "문서 길이와 요청 형식을 확인하세요. 입력과 출력은 합계 2048토큰 이내여야 합니다.")
    if response.status_code != 200:
        raise HTTPException(502, "모델 호출에 실패했습니다. 튜터에게 URL과 토큰 권한을 확인하세요.")
    try:
        body = response.json()
        if engine == "transformers":
            if isinstance(body, list) and len(body) == 1:
                body = body[0]
            text = body["generated_text"]
        else:
            text = body["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty response")
    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(502, "모델 응답 형식이 예상과 다릅니다.") from None
    return {"answer": text.strip()}


PAGE_NOTICE = "쪽수는 PDF 뷰어에서 보이는 쪽 번호(표지 포함)입니다. 문서 하단에 인쇄된 쪽 번호와 다를 수 있어, 알 수 있는 경우 sources의 printed_page(문서 표기 쪽수)를 함께 보여 줍니다(printed_kind: exact=본문에서 읽음, inferred=문서의 일관된 차이로 추정)."


def split_sources(sources: list[dict], used: list[dict], status: str) -> dict:
    """화면용: [출처] = 코드가 답과 입력 쪽을 대조해 찾은 쪽(모델이 쓴 출처는 쓰지 않음), [후보] = 입력에 들어간 나머지 쪽(검색 순서).
    못 찾았을 때 안내문: 거절이면 '없음', 답변했는데 못 찾았으면 '후보 중 특정하지 못함'."""
    found = {(x["file"], x["page"]) for x in sources}
    note = "" if sources else ("없음 (지문에서 확인할 수 없는 질문)" if status == "abstained" else "후보 중 특정하지 못함")
    return {"main": sources, "note": note, "candidates": [{"file": u["source"], "page": u["page"]} for u in used if (u["source"], u["page"]) not in found]}


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>KoRAG 행정 질의응답</title>
<style>body{font-family:sans-serif;max-width:860px;margin:2em auto;padding:0 1em}textarea{width:100%;height:4em}pre{white-space:pre-wrap;background:#f6f6f6;padding:.8em}
.src{margin:.3em 0}.ev{color:#555;font-size:.9em;margin-left:1em}</style>
<h2>KoRAG 행정 질의응답</h2>
<textarea id="q" placeholder="질문을 입력하세요"></textarea><br><button id="b">질문하기</button> <span id="st"></span>
<h3>답변</h3><pre id="a"></pre><h3>[출처]</h3><div id="m"></div><h3>[후보]</h3><div id="c"></div><h3>정보</h3><pre id="i"></pre>
<script>
const $=id=>document.getElementById(id);
function show(el,list,note){el.textContent="";if(!list.length){el.textContent=note||"없음";return}
 for(const s of list){const d=document.createElement("div");d.className="src";
  const pp=s.printed_page?` (문서 표기 ${s.printed_page}쪽)`:"";d.textContent=`${s.file} ${s.page}쪽${pp}`;
  el.appendChild(d)}}
$("b").onclick=async()=>{$("st").textContent="답변 생성 중...";
 try{const r=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:$("q").value})});
  const j=await r.json();if(!r.ok){$("st").textContent="오류 "+r.status+": "+(j.detail||"");return}
  $("a").textContent=j.answer;show($("m"),j.source_main,j.source_note);show($("c"),j.source_candidates);
  $("i").textContent=`모델: ${j.model}
상태: ${j.status}
처리 시간: ${j.timings.total_s}초 (검색 ${j.timings.retrieval_s}초, 생성 ${j.timings.generation_s}초)
프롬프트: ${j.prompt_version}
Langfuse trace: ${j.trace_id||"없음"}`;$("st").textContent=""}
 catch(e){$("st").textContent="요청 실패"}};
</script></html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return PAGE


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


@app.post("/ask")
async def ask(body: Ask, request: Request):
    """질문만 받아 검색(RAG)으로 지문을 찾고, 모델 답변과 근거·출처를 돌려준다. 평가용 정답·기대 행동은 받지 않는다."""
    service = request.app.state.rag
    if service is None:
        raise HTTPException(503, "RAG 설정이 없습니다. 환경변수 RAG_CONFIG에 서비스 설정 파일 경로를 넣고 다시 실행하세요.")
    try:
        r = await service.answer(body.question)
    except GenerationError as e:
        raise HTTPException(e.status_code, e.message) from None
    shown = split_sources(r.sources, r.used, r.status)
    trace_id = getattr(service.tracer, "last_trace_id", None)   # Langfuse를 켰을 때만 값이 있다
    return {"answer": r.answer, "status": r.status, "sources": r.sources, "source_method": r.source_method, "source_main": shown["main"], "source_note": shown["note"], "source_candidates": shown["candidates"], "model_sources": r.model_sources,
            "trace_id": trace_id, "model": r.model, "prompt_version": r.prompt_version,
            "timings": r.timings, "usage": r.usage, "evidence": r.used, "context": r.context, "retrieved": r.retrieved, "truncated": r.truncated,
            "format_ok": r.format_ok, "page_notice": PAGE_NOTICE}
