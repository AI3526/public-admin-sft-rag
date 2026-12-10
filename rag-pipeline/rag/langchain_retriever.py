"""LangChain 검색기 어댑터. 우리 검색기(BM25+KURE 하이브리드 등)를 LangChain `BaseRetriever`로 감싼다.
서비스는 이 어댑터의 `invoke(질문)`으로 지문 후보(Document)를 받는다. 검색 결과(순서·점수)는 감싸기 전과 똑같다.
Document.page_content = 쪽 본문, metadata = chunk_id, doc_id, source(파일명), page, rank, score."""
from __future__ import annotations
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from .retrievers.base import Retriever
from .schema import Chunk, Hit


class RagLangChainRetriever(BaseRetriever):
    inner: Retriever
    chunk_by_id: dict[str, Chunk]
    k: int = 5

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        docs = []
        for h in self.inner.retrieve(query, self.k):
            c = self.chunk_by_id[h.chunk_id]
            docs.append(Document(page_content=c.text, metadata={"chunk_id": h.chunk_id, "doc_id": h.doc_id, "source": c.source, "page": c.page,
                                                                "rank": h.rank, "score": h.score}))
        return docs


def hits_from_documents(docs: list[Document]) -> list[Hit]:
    """LangChain Document 목록을 파이프라인의 Hit 목록으로 되돌린다."""
    return [Hit(d.metadata["chunk_id"], d.metadata["doc_id"], d.metadata["score"], d.metadata["rank"]) for d in docs]
