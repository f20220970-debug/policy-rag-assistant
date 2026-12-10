import numpy as np

from rag.chunking import chunk_document
from rag.retrievers import BM25, HybridRetriever, rrf, tokenize


def test_chunks_carry_title_and_heading(chunks):
    c = next(c for c in chunks if c.chunk_id.endswith("-2.1") and c.doc_id.startswith("P"))
    assert c.heading == "Waiting period for pre-existing diseases"
    assert c.title in c.indexed_text


def test_corpus_size(chunks):
    assert len({c.doc_id for c in chunks}) == 40


def test_tokenize_drops_stopwords():
    assert tokenize("The room rent of the policy") == ["room", "rent", "policy"]


def test_bm25_prefers_matching_insurer(chunks):
    bm = BM25(chunks)
    s = bm.scores("Dhruva Health Senior Citizen room rent")
    top = chunks[int(np.argmax(s))]
    assert top.title.startswith("Dhruva Health Senior Citizen")


def test_rrf_rewards_agreement():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = rrf([a, b])
    assert fused.argmax() == 1


def test_hybrid_returns_k(chunks):
    r = HybridRetriever(chunks)
    assert len(r.search("grace period for renewal", k=7)) == 7
