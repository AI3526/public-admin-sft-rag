"""인쇄 쪽 번호 찾기(정확/추정/없음)와 서비스 응답의 출처 보강을 확인한다."""
import unittest

from rag.context import ApproxCounter, ContextBuilder
from rag.generators import FakeGenerator
from rag.pages import PrintedPageIndex, printed_marker
from rag.prompts import get_prompt
from rag.retrievers import build_retriever
from rag.schema import Chunk, Document
from rag.service import RagService


def doc(src, page, text):
    return Document(f"{src}#{page}", src, text, source=src, page=page)


class PrintedPageTest(unittest.TestCase):
    def test_marker(self):
        self.assertEqual(printed_marker("- 3 - 보도자료 내용"), 3)
        self.assertEqual(printed_marker("본문 내용 끝 - 12 -"), 12)
        self.assertIsNone(printed_marker("표지 2024년 보고서"))

    def test_exact_and_inferred(self):
        # a.pdf: PDF 쪽 = 인쇄 쪽 + 1(표지) 이 일관되고, 5쪽만 표기가 없음 → 5쪽은 추정
        docs = [doc("a.pdf", 1, "표지"), doc("a.pdf", 2, "- 1 - 가"), doc("a.pdf", 3, "- 2 - 나"), doc("a.pdf", 4, "- 3 - 다"), doc("a.pdf", 5, "라 마"),
                doc("b.pdf", 1, "표기 없는 문서"), doc("b.pdf", 2, "역시 없음")]
        idx = PrintedPageIndex(docs)
        self.assertEqual(idx.label("a.pdf", 3), {"printed_page": 2, "kind": "exact"})
        self.assertEqual(idx.label("a.pdf", 5), {"printed_page": 4, "kind": "inferred"})
        self.assertIsNone(idx.label("a.pdf", 1))      # 표지: 인쇄 번호 없음(차이를 적용하면 0)
        self.assertIsNone(idx.label("b.pdf", 2))      # 표기 없는 문서

    def test_service_adds_printed_page(self):
        chunks = [Chunk("a.pdf#3#0", "a.pdf#3", "a", "내진율은 78.1%이다.", source="a.pdf", page=3, parent_id="a.pdf#3")]
        retriever = build_retriever({"type": "bm25"})
        retriever.build(chunks)
        counter = ApproxCounter()
        docs = [doc("a.pdf", 2, "- 1 - 가"), doc("a.pdf", 3, "- 2 - 내진율은 78.1%이다."), doc("a.pdf", 4, "- 3 - 다")]
        svc = RagService(retriever, chunks, ContextBuilder(counter), get_prompt("v1"), FakeGenerator("[답변]: 78.1%\n[출처]: a.pdf 3쪽"), counter, retrieve_k=3, page_index=PrintedPageIndex(docs))
        r = svc.answer_sync("내진율은?")
        self.assertEqual(r.sources[0]["page"], 3)
        self.assertEqual((r.sources[0]["printed_page"], r.sources[0]["printed_kind"]), (2, "exact"))
        self.assertEqual(r.sources[0]["file_resolved"], "a.pdf")


if __name__ == "__main__":
    unittest.main()
