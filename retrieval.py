from functools import lru_cache
from pathlib import Path
import numpy as np

from chunker import load_corpus
from lexical import BM25

FICS = Path(__file__).with_name("fics_new")
MODES = ("dense", "bm25", "hybrid")
POOL = 20
TOP_K = 5
CE_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

def ranking(scores):
    arr = np.asarray(scores)
    order = np.argsort(-arr, kind="stable")
    return order.tolist()

def rrf(dense, lexical, n, k=60):
    scores = np.zeros(n)
    for ids in (dense, lexical):
        for rank, idx in enumerate(ids, start=1):
            scores[idx] += 1 / (k + rank)

    return ranking(scores)

@lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CE_NAME, max_length=512)

class Search:
    def __init__(self):
        self.chunks = load_corpus(FICS)
        if not self.chunks:
            raise ValueError("В fics_new нужны непустые файлы .txt в UTF-8")
        self.bm = None
        self.vecs = None

    def dense(self, query):
        from embanding import chunk_vecs, query_vec
        if self.vecs is None:
            self.vecs = chunk_vecs(self.chunks)
        return ranking(self.vecs @ query_vec(query))

    def retrieve(self, query, mode="hybrid"):
        if mode not in MODES:
            raise ValueError(f"Неизвестный режим {mode}")
        if not query.strip():
            return []
        if mode == "dense":
            return self.dense(query)
        if self.bm is None:
            self.bm = BM25(c["text"] for c in self.chunks)

        scores = self.bm.scores(query)
        lexical = [i for i in ranking(scores) if scores[i] > 0]
        if mode == "bm25":
            return lexical
        return rrf(self.dense(query), lexical, len(self.chunks))

    def search(self, query, mode="hybrid", rerank=False):
        ids = self.retrieve(query, mode)[:POOL]
        if rerank and len(ids) > 1:
            pairs = [(query, self.chunks[i]["text"]) for i in ids]
            scores = cross_encoder().predict(
                pairs, batch_size=8, show_progress_bar=False
            )
            ids = [ids[j] for j in ranking(np.asarray(scores).reshape(-1))]
        return ids
