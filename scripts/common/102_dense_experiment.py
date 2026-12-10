"""v3 임베딩·하이브리드 실험(계획: korag_v3/docs/rag-experiment-plan.md 맨 아래 '추가 계획'). 쪽 단위 입력 형식은 고정하고 검색기만 바꾼다.
실행(rag-pipeline 폴더에서):
  uv run --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cu128 python -X utf8 ../korag_v3/scripts/common/102_dense_experiment.py [kure hybrid_kure arctic hybrid_arctic | summary]
결과: korag_v3/data/results/common/chunk_exp_<설정>.json (101과 같은 형식), 임베딩 캐시 emb_<모델>.npy"""
import sys, os, json, time, importlib.util
import numpy as np
sys.path.insert(0, '.')
spec = importlib.util.spec_from_file_location('exp101', '../korag_v3/scripts/common/101_chunk_experiment.py')
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
from rag.schema import Hit
from rag.retrievers.base import Retriever
from rag.retrievers.bm25 import BM25Retriever
from rag.retrievers.hybrid import HybridRetriever

MODELS = {'kure': ('nlpai-lab/KURE-v1', ''), 'arctic': ('dragonkue/snowflake-arctic-embed-l-v2.0-ko', 'query: ')}
_ST = {}

class DenseRetriever(Retriever):
    def __init__(self, key):
        self.key = key; self.mname, self.qprefix = MODELS[key]; self.t_embed = 0.0
    def _model(self):
        if self.key not in _ST:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(self.mname, device='cuda'); m.max_seq_length = 1024; m.half(); _ST[self.key] = m
        return _ST[self.key]
    def build(self, chunks):
        self.chunks = chunks
        cache = E.OUT + f'emb_{self.key}.npy'; ids = E.OUT + f'emb_{self.key}.ids.json'
        cid = [c.chunk_id for c in chunks]
        if os.path.exists(cache) and json.load(open(ids, encoding='utf-8')) == cid:
            self.M = np.load(cache); return
        t0 = time.time()
        texts = [f'{c.title}\n{c.text}' for c in chunks]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        v = self._model().encode([texts[i] for i in order], batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        M = np.zeros_like(v); M[order] = v
        self.M = M.astype(np.float32); np.save(cache, self.M); json.dump(cid, open(ids, 'w', encoding='utf-8'))
        self.t_embed = time.time() - t0; print(f'  {self.key} 임베딩 {len(chunks)}개 {self.t_embed:.0f}초', flush=True)
    def retrieve(self, query, k):
        q = self._model().encode([self.qprefix + query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        s = self.M @ q; top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i].chunk_id, self.chunks[i].doc_id, round(float(s[i]), 6), r) for r, i in enumerate(top, 1)]
    def describe(self): return {'type': 'dense', 'model': self.mname}

class RerankRetriever(Retriever):
    def __init__(self, base, n=30, mname='BAAI/bge-reranker-v2-m3'):
        self.base, self.n, self.mname = base, n, mname; self.t = 0.0; self.calls = 0
    def build(self, chunks):
        self.base.build(chunks); self.cby = {c.chunk_id: c for c in chunks}
        from sentence_transformers import CrossEncoder
        self.ce = CrossEncoder(self.mname, device='cuda', max_length=768, model_kwargs={'torch_dtype': 'float16'})
    def retrieve(self, query, k):
        t0 = time.time()
        hits = self.base.retrieve(query, max(k, self.n)); head, tail = hits[:self.n], hits[self.n:]
        sc = self.ce.predict([(query, f'{self.cby[h.chunk_id].title}' + chr(10) + self.cby[h.chunk_id].text) for h in head], batch_size=16, show_progress_bar=False)
        order = sorted(range(len(head)), key=lambda i: -float(sc[i]))
        out = [Hit(head[i].chunk_id, head[i].doc_id, round(float(sc[i]), 6), r) for r, i in enumerate(order, 1)]
        out += [Hit(h.chunk_id, h.doc_id, h.score, len(out) + j + 1) for j, h in enumerate(tail)]
        self.t += time.time() - t0; self.calls += 1
        return out[:k]
    def describe(self): return {'type': 'rerank', 'model': self.mname, 'n': self.n}

FACT = {
    'kure': lambda: DenseRetriever('kure'),
    'hybrid_kure': lambda: HybridRetriever([BM25Retriever(index_title=True), DenseRetriever('kure')], rrf_k=60, candidates=50),
    'rerank_hybrid': lambda: RerankRetriever(HybridRetriever([BM25Retriever(index_title=True), DenseRetriever('kure')], rrf_k=60, candidates=50), n=30),
    'arctic': lambda: DenseRetriever('arctic'),
    'hybrid_arctic': lambda: HybridRetriever([BM25Retriever(index_title=True), DenseRetriever('arctic')], rrf_k=60, candidates=50),
}

def summary():
    names = ['whole'] + [n for n in FACT if os.path.exists(E.OUT + f'chunk_exp_{n}.json')]
    L = ['# v3 임베딩·하이브리드 실험 결과 (자동 생성)', '', '쪽 단위·입력 3,712토큰 고정, 검색기만 다름. whole = BM25(기준선). 계획: `korag_v3/docs/rag-experiment-plan.md` 맨 아래.', '',
         '| 검색기 | 원래(140) | 변형(280) | **평균(주)** | 개발 28 | 원래 page_hit | 원래 MRR | 변형 MRR | 실행 초(인덱스 포함) |', '|---|---|---|---|---|---|---|---|---|']
    for n in names:
        r = json.load(open(E.OUT + f'chunk_exp_{n}.json', encoding='utf-8')); R = r['results']
        so, _ = E.rate(R['train_orig'], 'strict'); sv, _ = E.rate(R['train_varA'] + R['train_varB'], 'strict'); sd, _ = E.rate(R['dev'], 'strict', False)
        po, _ = E.rate(R['train_orig'], 'page_hit')
        mrr = lambda rows: sum(1 / x['rank'] for x in rows if x['rank']) / len(rows)
        L.append(f"| {n} | {so:.1%} | {sv:.1%} | **{(so + sv) / 2:.1%}** | {sd:.1%} | {po:.1%} | {mrr(R['train_orig']):.3f} | {mrr(R['train_varA'] + R['train_varB']):.3f} | {r['seconds']} |")
    open(E.OUT + 'dense_exp_summary.md', 'w', encoding='utf-8').write('\n'.join(L)); print('\n'.join(L))

if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['summary']: summary(); sys.exit()
    sets, weak = E.load_sets()
    for n in (args or ['kure', 'hybrid_kure']):
        E.run_config(n, E.CONFIGS['whole'], sets, ret_factory=FACT[n])
    summary()
