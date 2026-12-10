"""RAG 서비스 본체: 질문 → 검색 → 문맥 만들기 → 프롬프트 → 모델 호출 → 답변 해석.
부품(검색기, 문맥 만들기, 프롬프트, 생성기, 트레이서)은 모두 설정 한 줄로 갈아 끼운다. FastAPI(app.py)는 이 클래스만 부른다.
평가 질문의 정답·기대 행동은 여기로 들어오지 않는다(질문 글만 받는다)."""
from __future__ import annotations
import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from .adapters import build_adapter
from .answer_parser import ParsedAnswer, parse_answer
from .chunking import chunk_documents
from .citation import attribute
from .context import ContextBuilder, TokenCounter, build_counter
from .generators import Generator, build_generator
from .langchain_retriever import RagLangChainRetriever, hits_from_documents
from .pages import PrintedPageIndex
from .prompts import PromptTemplate, get_prompt
from .retrievers import Retriever, build_retriever
from .schema import Chunk
from .tracing import NullTracer, Tracer, build_tracer


@dataclass
class RagResult:
    question: str
    answer: str                    # [답변] 부분
    status: str                    # answered | abstained
    sources: list[dict]            # 화면에 보일 출처. 코드가 답변 내용과 입력 쪽을 맞춰 정한다(citation.py) [{"file", "page", "evidence"}]
    source_method: str             # code | none (citation.Attribution.method)
    model_sources: list[dict]      # 모델이 [출처] 줄에 쓴 것. 화면에 쓰지 않고 기록용으로만 남긴다
    raw_answer: str                # 모델이 생성한 전체 문장
    format_ok: bool
    retrieved: list[dict]          # 검색 결과(순위, 조각 ID, 문서, 쪽, 점수) 전체
    used: list[dict]               # 실제 입력에 들어간 조각(문서, 쪽)
    truncated: bool
    context: str                   # 모델에 보낸 지문
    prompt_version: str
    model: str
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)   # retrieval_s, generation_s, total_s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RagService:
    def __init__(self, retriever: Retriever, chunks: list[Chunk], context_builder: ContextBuilder, prompt: PromptTemplate,
                 generator: Generator, counter: TokenCounter, tracer: Tracer | None = None, retrieve_k: int = 5,
                 page_index: PrintedPageIndex | None = None):
        self.retriever, self.chunks = retriever, chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.context_builder, self.prompt, self.generator = context_builder, prompt, generator
        self.counter, self.tracer, self.retrieve_k = counter, tracer or NullTracer(), retrieve_k
        self.page_index = page_index
        self.lc_retriever = RagLangChainRetriever(inner=retriever, chunk_by_id=self.chunk_by_id, k=retrieve_k)   # 검색은 LangChain 검색기를 거친다

    @classmethod
    def from_config(cls, cfg: dict, generator: Generator | None = None, tracer: Tracer | None = None) -> "RagService":
        root = cfg.get("project_root", "..")
        adapter = build_adapter(cfg["dataset"], {"project_root": root, **cfg.get("adapter", {})})
        docs = adapter.documents()
        chunks = chunk_documents(docs, cfg.get("chunking", {"strategy": "whole"}))
        retriever = build_retriever(cfg["retriever"])
        retriever.build(chunks)
        ctx_cfg = cfg.get("context", {})
        counter = build_counter(ctx_cfg.get("counter"))
        builder = ContextBuilder(counter, max_input_tokens=ctx_cfg.get("max_input_tokens", 1664), max_pages=ctx_cfg.get("max_pages", 2),
                                 expand=ctx_cfg.get("expand", "none"), neighbors=ctx_cfg.get("neighbors", 1),
                                 reserve_tokens=ctx_cfg.get("reserve_tokens", 0))
        if builder.expand != "none":
            builder.index(chunks, chunk_documents(docs, {"strategy": "whole"}))
        prompt = get_prompt(cfg.get("prompt", {}).get("version", "v1"))
        generator = generator or build_generator(cfg["generator"])
        tracer = tracer or build_tracer(cfg.get("tracer"))
        return cls(retriever, chunks, builder, prompt, generator, counter, tracer, retrieve_k=cfg.get("retrieve_k", 5), page_index=PrintedPageIndex(docs))

    def describe(self) -> dict:
        return {"retriever": {"framework": "langchain BaseRetriever", **self.retriever.describe()}, "context": {"max_input_tokens": self.context_builder.max_input, "max_pages": self.context_builder.max_pages,
                "counter": self.counter.describe(), "expand": self.context_builder.expand}, "prompt_version": self.prompt.version, "generator": self.generator.describe(), "retrieve_k": self.retrieve_k}

    async def answer(self, question: str) -> RagResult:
        t_all = time.perf_counter()
        with self.tracer.trace("rag-query", input={"question": question}, metadata=self.describe()) as trace:
            with self.tracer.span("retrieval", input={"question": question, "k": self.retrieve_k}) as sp:
                t0 = time.perf_counter()
                hits = hits_from_documents(self.lc_retriever.invoke(question))   # LangChain 검색기(감싼 우리 검색기)
                t_ret = time.perf_counter() - t0
                retrieved = [{"rank": h.rank, "chunk_id": h.chunk_id, "doc_id": h.doc_id, "source": self.chunk_by_id[h.chunk_id].source,
                              "page": self.chunk_by_id[h.chunk_id].page, "score": h.score} for h in hits]
                sp.update(output=retrieved)
            with self.tracer.span("context-construction", input={"max_input_tokens": self.context_builder.max_input}) as sp:
                extra = self.counter.count(self.prompt.system) + self.counter.count(question) + 16   # 시스템 프롬프트, 질문, 머리글·줄바꿈 여유
                built = self.context_builder.build(hits, self.chunk_by_id, extra_tokens=extra)
                used = [{"source": c.source, "page": c.page, "chunk_id": c.chunk_id} for c in built.chunks]
                sp.update(output={"used": used, "dropped": built.dropped, "truncated": built.truncated, "context_chars": len(built.text)})
            messages = self.prompt.messages(built.text, question)
            with self.tracer.span("answer-generation", input=messages, kind="generation") as sp:
                gen = await self.generator.generate(messages)   # GenerationError는 그대로 올려 보낸다
                sp.update(output=gen.text, model=gen.model, usage=gen.usage, metadata={"settings": gen.settings, "prompt_version": self.prompt.version})
            with self.tracer.span("citation-and-status") as sp:
                parsed: ParsedAnswer = parse_answer(gen.text)
                model_sources = [dict(x) for x in parsed.sources]
                if parsed.status == "abstained":
                    att = attribute("", [])   # 거절 답변에는 출처를 붙이지 않는다
                else:
                    att = attribute(parsed.answer, built.chunks)
                self._add_printed_pages(att.sources, built.chunks)
                sp.update(output={"status": parsed.status, "sources": att.sources, "source_method": att.method, "model_sources(기록용)": model_sources, "format_ok": parsed.format_ok})
            total = time.perf_counter() - t_all
            result = RagResult(question=question, answer=parsed.answer, status=parsed.status, sources=att.sources, source_method=att.method,
                               model_sources=model_sources, raw_answer=gen.text,
                               format_ok=parsed.format_ok, retrieved=retrieved, used=used, truncated=built.truncated, context=built.text,
                               prompt_version=self.prompt.version, model=gen.model, usage=gen.usage,
                               timings={"retrieval_s": round(t_ret, 4), "generation_s": gen.latency_s, "total_s": round(total, 4)})
            trace.update(output={"status": result.status, "model": result.model, "timings": result.timings})
        self.tracer.flush()
        return result

    def _add_printed_pages(self, sources: list[dict], used: list[Chunk]) -> None:
        """모델이 쓴 출처(파일명, PDF 쪽)에 실제 파일명과 문서에 인쇄된 쪽 번호(알 수 있을 때)를 덧붙인다. 모델이 쓴 쪽이 입력에 들어간 쪽일 때만 찾는다."""
        if self.page_index is None:
            return
        for src in sources:
            cands = [c for c in used if c.page == src["page"]]
            if len(cands) > 1:
                cands = [c for c in cands if c.source[:12] in src["file"] or src["file"][:12] in c.source] or cands
            if not cands:
                continue
            c = cands[0]
            src["file_resolved"] = c.source
            label = self.page_index.label(c.source, c.page)
            if label:
                src["printed_page"], src["printed_kind"] = label["printed_page"], label["kind"]

    def answer_sync(self, question: str) -> RagResult:
        return asyncio.run(self.answer(question))
