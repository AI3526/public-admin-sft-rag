"""유료 API를 호출하지 않고 연결 계약과 오류 처리를 검증합니다."""
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from app import app

INPUT = {"doc_title": "문서", "context": "신청 기한은 30일입니다.", "question": "기한은?"}


class ServiceTest(unittest.TestCase):
    def call(self, engine, response=None, failure=None, question=INPUT):
        seen = []
        async def post(client, url, **kwargs):
            seen.append((url, kwargs["json"]))
            if failure:
                raise failure
            return response
        env = {"HF_ENDPOINT_URL": "https://test.endpoints.huggingface.cloud", "HF_TOKEN": "test-placeholder", "HF_ENGINE": engine}
        with patch.dict(os.environ, env), patch.object(httpx.AsyncClient, "post", post):
            with TestClient(app) as client:
                result = client.post("/answer", json=question)
        return result, seen

    def test_transformers_contract(self):
        result, seen = self.call("transformers", httpx.Response(200, json=[{"generated_text": "30일"}]))
        self.assertEqual(result.json(), {"answer": "30일"})
        self.assertEqual(seen[0][1], {"inputs": INPUT})

    def test_vllm_contract(self):
        result, seen = self.call("vllm", httpx.Response(200, json={"choices": [{"message": {"content": "30일"}}]}))
        self.assertEqual(result.status_code, 200)
        self.assertTrue(seen[0][0].endswith("/v1/chat/completions"))
        self.assertEqual(seen[0][1]["model"], "finance-legal-sft")
        self.assertFalse(seen[0][1]["chat_template_kwargs"]["enable_thinking"])

    def test_failure_mapping(self):
        for upstream, expected in [(429, 503), (503, 503), (401, 502), (400, 400)]:
            result, _ = self.call("transformers", httpx.Response(upstream, text="private upstream details"))
            self.assertEqual(result.status_code, expected)
            self.assertNotIn("private", result.text)
        result, _ = self.call("transformers", failure=httpx.ReadTimeout("secret"))
        self.assertEqual(result.status_code, 504)
        result, _ = self.call("vllm", httpx.Response(200, json={"choices": []}))
        self.assertEqual(result.status_code, 502)

    def test_blank_input_rejected_without_api_call(self):
        for field in ("question", "context", "doc_title"):
            with self.subTest(field=field):
                result, seen = self.call("transformers", question={**INPUT, field: "  \n "})
                self.assertEqual(result.status_code, 422)
                self.assertEqual(seen, [])

    def test_team_key_uses_team_server_and_selected_model(self):
        for model in ("qwen3-14b-base", "team01-sft"):
            env = {"TEAM_API_URL": "https://class.example.org", "TEAM_API_KEY": "test-team-key",
                   "SERVICE_MODEL": model}
            seen = []

            async def post(client, url, **kwargs):
                seen.append((url, client.headers["Authorization"], kwargs["json"]["model"]))
                return httpx.Response(200, json={"choices": [{"message": {"content": "30일"}}]})

            with patch.dict(os.environ, env, clear=True), patch.object(httpx.AsyncClient, "post", post):
                with TestClient(app) as client:
                    self.assertEqual(client.post("/answer", json=INPUT).json(), {"answer": "30일"})
            self.assertEqual(seen, [("https://class.example.org/v1/chat/completions", "Bearer test-team-key", model)])

    def test_vllm_preserves_source_whitespace(self):
        context = "  신청 기한은 30일입니다.\n"
        result, seen = self.call("vllm", httpx.Response(200, json={"choices": [{"message": {"content": "30일"}}]}),
                                 question={**INPUT, "context": context})
        self.assertEqual(result.status_code, 200)
        self.assertIn("지문:\n" + context + "\n\n질문:", seen[0][1]["messages"][1]["content"])  # D14: 문서 제목 없이 지문만 넣는 공통 프롬프트 형식

    def test_classroom_direct_call_for_base_and_team_models(self):
        url = "https://example.endpoints.huggingface.cloud"
        for name in ("qwen3-14b-base", "team01-sft"):
            env = {"HF_ENDPOINT_URL": url, "HF_ENGINE": "vllm", "HF_TOKEN": "example-hf-call",
                   "SERVICE_MODEL": name, "TEAM_API_URL": "https://stale.example.org",
                   "TEAM_API_KEY": "old-classroom-key"}
            async def post(client, target, **kwargs):
                self.assertEqual(target, url + "/v1/chat/completions")
                self.assertEqual(client.headers["Authorization"], "Bearer example-hf-call")
                self.assertEqual(kwargs["json"]["model"], name)
                return httpx.Response(200, json={"choices": [{"message": {"content": "30일"}}]})

            with self.subTest(name=name), patch.dict(os.environ, env, clear=True), patch.object(httpx.AsyncClient, "post", post):
                with TestClient(app) as client:
                    self.assertEqual(client.post("/answer", json=INPUT).json(), {"answer": "30일"})


class AskTest(unittest.TestCase):
    """/ask: 검색 → 문맥 → 모델 호출 → 답변 해석 흐름(가짜 생성기, 네트워크 없음)."""
    def test_ask_endpoint(self):
        from rag.context import ApproxCounter, ContextBuilder
        from rag.generators import FakeGenerator
        from rag.prompts import get_prompt
        from rag.retrievers import build_retriever
        from rag.schema import Chunk
        from rag.service import RagService
        chunks = [Chunk("a#2", "a", "보도자료", "내진율은 전년 75.1% 대비 3.0%p 증가한 78.1%이다.", source="a.pdf", page=2)]
        retriever = build_retriever({"type": "bm25"})
        retriever.build(chunks)
        counter = ApproxCounter()
        svc = RagService(retriever, chunks, ContextBuilder(counter), get_prompt("v1"), FakeGenerator("[답변]: 78.1%입니다.\n[출처]: a.pdf 2쪽", model="fake"), counter, retrieve_k=3)
        env = {"HF_ENDPOINT_URL": "https://test.endpoints.huggingface.cloud", "HF_TOKEN": "test-placeholder", "HF_ENGINE": "vllm"}
        with patch.dict(os.environ, env):
            with TestClient(app) as client:
                self.assertEqual(client.post("/ask", json={"question": "내진율은?"}).status_code, 503)   # RAG_CONFIG 없으면 안내
                app.state.rag = svc
                res = client.post("/ask", json={"question": "내진율은 얼마인가?"})
                app.state.rag = None
        body = res.json()
        self.assertEqual((res.status_code, body["status"], body["answer"], body["model"]), (200, "answered", "78.1%입니다.", "fake"))
        self.assertEqual([(x["file"], x["page"]) for x in body["sources"]], [("a.pdf", 2)])   # 코드가 답변과 입력 쪽을 대조해 정한 출처
        self.assertEqual([(x["file"], x["page"]) for x in body["source_main"]], [("a.pdf", 2)])
        self.assertEqual(body["source_candidates"], [])
        self.assertEqual(body["model_sources"], [{"file": "a.pdf", "page": 2}])   # 모델이 쓴 출처는 기록용으로만 남는다
        self.assertIn("PDF 뷰어", body["page_notice"])
        self.assertIn("[문서1] a.pdf (2쪽)", body["context"])


if __name__ == "__main__":
    unittest.main()
