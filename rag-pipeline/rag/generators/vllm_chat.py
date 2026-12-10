"""튜터가 배포한 vLLM(OpenAI 호환 chat completions) Endpoint 호출. student-fastapi/app.py의 vLLM 분기와 같은 요청 모양.
주소·토큰·모델명은 환경변수에서 읽는다(코드와 기록에 남기지 않는다). 생성 설정은 기본 모델과 학습 모델 비교에서 똑같이 쓰는 값(탐욕 디코딩)."""
from __future__ import annotations
import os
import time
import httpx
from .base import GenerationError, GenerationResult, Generator


class VLLMChatGenerator(Generator):
    def __init__(self, url_env: str = "TEAM_API_URL", token_env: str = "TEAM_API_KEY", model_env: str = "SERVICE_MODEL",
                 default_model: str = "qwen3-14b-base", max_tokens: int = 384, timeout_s: float = 180.0,
                 client: httpx.AsyncClient | None = None):
        url = os.environ.get(url_env, "").rstrip("/")
        token = os.environ.get(token_env, "").strip()
        if not url.startswith("https://"):
            raise ValueError(f"환경변수 {url_env}에 튜터가 전달한 HTTPS 주소를 넣으세요.")
        if not token:
            raise ValueError(f"환경변수 {token_env}에 튜터에게 받은 호출용 키를 넣으세요.")
        self.url = url + "/v1/chat/completions"
        self.model = os.environ.get(model_env, default_model)
        self.max_tokens = max_tokens
        self._own_client = client is None
        self.client = client or httpx.AsyncClient(headers={"Authorization": "Bearer " + token}, timeout=httpx.Timeout(timeout_s, connect=15), follow_redirects=False)
        self.settings = {"max_tokens": max_tokens, "temperature": 0, "top_p": 1, "top_k": -1, "repetition_penalty": 1,
                         "frequency_penalty": 0, "presence_penalty": 0, "seed": 42, "enable_thinking": False}

    async def generate(self, messages: list[dict]) -> GenerationResult:
        s = self.settings
        payload = {"model": self.model, "messages": messages, "chat_template_kwargs": {"enable_thinking": s["enable_thinking"]},
                   "max_tokens": s["max_tokens"], "temperature": s["temperature"], "top_p": s["top_p"], "top_k": s["top_k"],
                   "repetition_penalty": s["repetition_penalty"], "frequency_penalty": s["frequency_penalty"],
                   "presence_penalty": s["presence_penalty"], "seed": s["seed"]}
        t0 = time.perf_counter()
        try:
            r = await self.client.post(self.url, json=payload)
        except httpx.TimeoutException:
            raise GenerationError(504, "모델 응답 시간이 초과되었습니다.") from None
        except httpx.HTTPError:
            raise GenerationError(502, "모델 서버에 연결하지 못했습니다.") from None
        latency = time.perf_counter() - t0
        if r.status_code == 409:
            raise GenerationError(409, "팀 모델이 준비되면 사용할 수 있습니다. 기본 모델로 먼저 호출하세요.")
        if r.status_code == 403:
            raise GenerationError(403, "팀 호출 키와 선택한 모델명을 확인하세요.")
        if r.status_code in (429, 503):
            raise GenerationError(503, "모델 서버가 준비 중이거나 사용 중입니다. 튜터에게 상태를 확인하세요.")
        if r.status_code in (400, 413, 422):
            raise GenerationError(400, "문서 길이와 요청 형식을 확인하세요. 입력과 출력은 합계 2048토큰 이내여야 합니다.")
        if r.status_code != 200:
            raise GenerationError(502, "모델 호출에 실패했습니다. 튜터에게 URL과 키 권한을 확인하세요.")
        try:
            body = r.json()
            text = body["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty response")
        except (ValueError, KeyError, IndexError, TypeError):
            raise GenerationError(502, "모델 응답 형식이 예상과 다릅니다.") from None
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return GenerationResult(text=text.strip(), model=self.model, latency_s=round(latency, 3), usage=usage, settings=dict(s))

    def describe(self) -> dict:
        return {"type": "vllm_chat", "model": self.model, "settings": dict(self.settings)}

    async def aclose(self) -> None:
        if self._own_client:
            await self.client.aclose()
