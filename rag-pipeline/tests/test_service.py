"""네트워크 없이 서비스 흐름과 부품 교체를 확인한다. 실행(rag-pipeline 폴더에서): uv run python -m unittest discover -s tests"""
import asyncio
import unittest

from rag.answer_parser import parse_answer
from rag.context import ApproxCounter, ContextBuilder
from rag.generators import FakeGenerator, GenerationError
from rag.prompts import get_prompt
from rag.retrievers import build_retriever
from rag.schema import Chunk
from rag.service import RagService
from rag.tracing import InMemoryTracer

CHUNKS = [
    Chunk("a#1", "a", "보도자료A", "청탁금지법 위반자에게 과태료 7만 원을 부과했다.", source="a.pdf", page=1),
    Chunk("b#3", "b", "보도자료B", "지역금융 협력모델 사업의 신청 기간은 5월 22일까지이다.", source="b.pdf", page=3),
    Chunk("c#2", "c", "보도자료C", "내진율은 전년 75.1% 대비 3.0%p 증가한 78.1%이다.", source="c.pdf", page=2),
]
BM25 = {"type": "bm25", "tokenizer": "char_ngram", "ngram": [2, 3]}


def make_service(reply, retriever_cfg=BM25, tracer=None, max_pages=2, max_input=1664):
    retriever = build_retriever(retriever_cfg)
    retriever.build(CHUNKS)
    counter = ApproxCounter()
    return RagService(retriever, CHUNKS, ContextBuilder(counter, max_input_tokens=max_input, max_pages=max_pages), get_prompt("v1"),
                      FakeGenerator(reply), counter, tracer, retrieve_k=3)


class ParserTest(unittest.TestCase):
    def test_answered(self):
        p = parse_answer("[답변]: 78.1%입니다.\n[출처]: c.pdf 2쪽")
        self.assertEqual((p.status, p.answer, p.sources, p.format_ok), ("answered", "78.1%입니다.", [{"file": "c.pdf", "page": 2}], True))

    def test_abstained(self):
        p = parse_answer("[답변]: 지문에서 확인할 수 없습니다.\n[출처]: 없음")
        self.assertEqual((p.status, p.sources), ("abstained", []))

    def test_multi_sources_and_paren(self):
        p = parse_answer("[답변]: x\n[출처]: 문서 (가).pdf (4쪽), 문서 (나).pdf 6쪽")
        self.assertEqual([s["page"] for s in p.sources], [4, 6])

    def test_missing_format(self):
        p = parse_answer("그냥 문장")
        self.assertFalse(p.format_ok)


class ServiceTest(unittest.TestCase):
    def test_flow_and_trace(self):
        tracer = InMemoryTracer()
        svc = make_service("[답변]: 5월 22일까지입니다.\n[출처]: b.pdf 3쪽", tracer=tracer)
        r = asyncio.run(svc.answer("지역금융 협력모델 사업의 신청 기간은?"))
        self.assertEqual(r.status, "answered")
        self.assertEqual(r.retrieved[0]["chunk_id"], "b#3")
        self.assertIn("[문서1] b.pdf (3쪽)", r.context)
        self.assertEqual([e["name"] for e in tracer.events], ["rag-query", "retrieval", "context-construction", "answer-generation", "citation-and-status"])
        self.assertEqual(tracer.events[3]["type"], "generation")
        sent = svc.generator.calls[0]
        self.assertEqual(sent[0]["role"], "system")
        self.assertTrue(sent[1]["content"].startswith("지문:\n[문서1]"))

    def test_page_limit_and_budget(self):
        svc = make_service("[답변]: x\n[출처]: 없음", max_pages=1)
        r = svc.answer_sync("내진율은 전년 대비 얼마나 증가했나? 과태료 신청 기간")
        self.assertEqual(len(r.used), 1)
        self.assertTrue(len(r.retrieved) >= 2)

    def test_truncation_when_over_budget(self):
        big = Chunk("big#1", "big", "큰문서", "내진율 " * 3000, source="big.pdf", page=1)
        retriever = build_retriever(BM25)
        retriever.build([big])
        counter = ApproxCounter()
        svc = RagService(retriever, [big], ContextBuilder(counter, max_input_tokens=800), get_prompt("v1"), FakeGenerator(), counter, retrieve_k=1)
        r = svc.answer_sync("내진율")
        self.assertTrue(r.truncated)
        self.assertLessEqual(counter.count(svc.prompt.system) + counter.count(r.context), 800)

    def test_generation_error_propagates(self):
        class Boom(FakeGenerator):
            async def generate(self, messages):
                raise GenerationError(503, "준비 중")
        svc = make_service("x")
        svc.generator = Boom()
        with self.assertRaises(GenerationError):
            svc.answer_sync("내진율")

    def test_hybrid_is_swappable(self):
        cfg = {"type": "hybrid", "retrievers": [BM25, {**BM25, "ngram": [2, 2]}], "rrf_k": 60}
        svc = make_service("[답변]: x\n[출처]: 없음", retriever_cfg=cfg)
        r = svc.answer_sync("지역금융 협력모델 신청 기간")
        self.assertEqual(r.retrieved[0]["chunk_id"], "b#3")
        self.assertEqual(svc.describe()["retriever"]["type"], "hybrid")


if __name__ == "__main__":
    unittest.main()
