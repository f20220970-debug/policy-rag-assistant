from .chunking import load_corpus
from .rerank import load_reranker
from .retrievers import HybridRetriever


class Pipeline:
    def __init__(self, corpus_dir, answerer=None, use_reranker=True, k_retrieve=20, k_final=5):
        self.chunks = load_corpus(corpus_dir)
        self.retriever = HybridRetriever(self.chunks)
        self.reranker = load_reranker() if use_reranker else None
        self.answerer = answerer
        self.k_retrieve, self.k_final = k_retrieve, k_final

    def retrieve(self, question: str):
        hits = self.retriever.search(question, k=self.k_retrieve)
        if self.reranker:
            return self.reranker.rerank(question, hits, k=self.k_final)
        return hits[: self.k_final]

    def ask(self, question: str):
        hits = self.retrieve(question)
        return self.answerer.answer(question, hits), hits
