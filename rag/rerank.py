"""Cross-encoder reranking of retrieved clauses."""
import os


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=256)

    def rerank(self, query, hits, k: int = 5):
        if not hits:
            return []
        scores = self.model.predict([(query, c.indexed_text) for c, _ in hits])
        ranked = sorted(zip(hits, scores), key=lambda x: -x[1])
        return [(c, float(s)) for (c, _), s in ranked[:k]]


def load_reranker():
    name = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    return None if name.lower() == "none" else CrossEncoderReranker(name)
