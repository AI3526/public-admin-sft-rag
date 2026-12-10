"""출처를 코드로 정하는 부분 시험(모델이 쓴 출처는 쓰지 않는다). 실행(rag-pipeline 폴더에서): uv run python -m unittest discover -s tests"""
import unittest
from rag.citation import attribute
from rag.schema import Chunk

P1 = Chunk("a#1", "a", "A", "SOC 부문 부채규모는 2022년 254.0조원에서 2026년 306.0조원으로 증가한다.\n금융 부문은 103.9조원이다.", source="a.pdf", page=1)
P2 = Chunk("a#2", "a", "A", "내진율은 전년 75.1% 대비 3.0%p 증가한 78.1%이다.", source="a.pdf", page=2)


class CitationTest(unittest.TestCase):
    def test_finds_page_by_content(self):
        r = attribute("SOC 부문 부채규모는 254.0조원에서 306.0조원으로 증가합니다.", [P2, P1])
        self.assertEqual((r.method, [s["page"] for s in r.sources]), ("code", [1]))
        self.assertIn("254.0", r.sources[0]["evidence"])

    def test_two_pages(self):
        r = attribute("SOC 부문 부채규모는 2022년 254.0조원에서 306.0조원으로 증가합니다. 내진율은 전년 75.1% 대비 3.0%p 증가한 78.1%입니다.", [P1, P2])
        self.assertEqual(sorted(s["page"] for s in r.sources), [1, 2])

    def test_no_match(self):
        r = attribute("전혀 다른 이야기입니다.", [P1, P2])
        self.assertEqual((r.method, r.sources), ("none", []))


if __name__ == "__main__":
    unittest.main()
