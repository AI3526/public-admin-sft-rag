"""조각 메타데이터와 엄격 지표(정답 수치 표시)를 확인한다."""
import unittest

from rag.answer_marks import AnswerMarks, numeric_tokens
from rag.chunking import chunk_documents, corpus_version
from rag.schema import Document

DOC = Document("f.pdf#1", "제목", "첫 문단입니다.\n둘째 문단은 조금 더 깁니다.\n셋째 문단.", source="f.pdf", page=1, metadata={"pool": "train"})


class ChunkMetaTest(unittest.TestCase):
    def test_paragraph_metadata(self):
        cs = chunk_documents([DOC], {"strategy": "paragraph", "max_chars": 20})
        self.assertEqual([(c.chunk_index, c.n_chunks) for c in cs], [(0, 3), (1, 3), (2, 3)])
        for c in cs:
            self.assertEqual(DOC.text[c.char_start:c.char_end], c.text)
            self.assertEqual((c.parent_id, c.pool), ("f.pdf#1", "train"))
        self.assertEqual(len({c.chunking_version for c in cs}), 1)

    def test_versions_change_with_config_and_corpus(self):
        a = chunk_documents([DOC], {"strategy": "whole"})[0]
        b = chunk_documents([DOC], {"strategy": "paragraph", "max_chars": 20})[0]
        self.assertNotEqual(a.chunking_version, b.chunking_version)
        self.assertEqual(a.corpus_version, b.corpus_version)
        other = Document("g.pdf#1", "t", "다른 본문", source="g.pdf", page=1)
        self.assertNotEqual(corpus_version([DOC]), corpus_version([DOC, other]))

    def test_token_count_optional(self):
        self.assertIsNone(chunk_documents([DOC], {"strategy": "whole"})[0].token_count)
        self.assertEqual(chunk_documents([DOC], {"strategy": "whole"}, counter=len)[0].token_count, len(DOC.text))


class AnswerMarksTest(unittest.TestCase):
    def test_tokens_skip_common_numbers(self):
        self.assertEqual(numeric_tokens(["254.0→306.0조원", "향후 5년간", "’22년"]), ["254.0", "306.0"])

    def test_check(self):
        m = AnswerMarks({"q1": ["1096.3", "48.3"], "q2": []})
        self.assertTrue(m.check("q1", "자산은 1,096.3조원, 48.3조원 증가"))
        self.assertFalse(m.check("q1", "자산은 1,096.3조원"))
        self.assertIsNone(m.check("q2", "아무 글"))
        self.assertFalse(m.evaluable("q2"))


if __name__ == "__main__":
    unittest.main()
