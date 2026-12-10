"""BM25, dense and hybrid retrieval over clause chunks."""
import math
import os
import re
from collections import Counter

import numpy as np

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of and or to in on for is are be by with any this that from at as it its per".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.docs = [tokenize(c.indexed_text) for c in chunks]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            out[i] = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


class Dense:
    """Sentence-transformer embeddings when a model is available, else LSA
    (TF-IDF plus truncated SVD) so the pipeline still runs offline."""

    def __init__(self, chunks: list[Chunk], model_name: str | None = None):
        self.chunks = chunks
        texts = [c.indexed_text for c in chunks]
        model_name = model_name or os.getenv("EMBED_MODEL")
        self.backend = "lsa"
        if model_name:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.matrix = self.model.encode(texts, normalize_embeddings=True)
            self.backend = model_name
        else:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            tfidf = self.vec.fit_transform(texts)
            self.svd = TruncatedSVD(n_components=min(128, tfidf.shape[1] - 1), random_state=0)
            m = self.svd.fit_transform(tfidf)
            self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)

    def scores(self, query: str) -> np.ndarray:
        if self.backend == "lsa":
            q = self.svd.transform(self.vec.transform([query]))[0]
            q = q / max(np.linalg.norm(q), 1e-9)
        else:
            q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.matrix @ q


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of several score arrays."""
    fused = np.zeros(len(rankings[0]))
    for scores in rankings:
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        fused += 1.0 / (k + ranks + 1)
    return fused


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], dense_model: str | None = None):
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.dense = Dense(chunks, dense_model)

    def search(self, query: str, k: int = 10, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        if mode == "bm25":
            s = self.bm25.scores(query)
        elif mode == "dense":
            s = self.dense.scores(query)
        else:
            s = rrf([self.bm25.scores(query), self.dense.scores(query)])
        top = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in top]
