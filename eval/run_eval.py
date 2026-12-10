"""Retrieval and answer evaluation.

    python -m eval.run_eval --retrieval-only     # no API key needed
    python -m eval.run_eval                      # adds answer accuracy and refusals

Retrieval: hit@3 on the 90 answerable questions, i.e. the gold clause is
in the top 3, for BM25, dense, hybrid and hybrid plus reranker.
Answers: correct if the gold value appears in the answer and the gold
clause is cited. Refusals: share of the 30 unanswerable questions refused.
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from rag.chunking import load_corpus
from rag.rerank import load_reranker
from rag.retrievers import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus" / "docs"


def hit_at(hits, gold, k=3):
    return any(c.chunk_id == gold for c, _ in hits[:k])


def value_in(answer: str, value) -> bool:
    if value is None:
        return True
    if isinstance(value, int):
        nums = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", answer)}
        return value in nums
    return False


def retrieval_eval(questions, retriever, reranker):
    rows = {}
    answerable = [q for q in questions if q["answerable"]]
    for mode in ("bm25", "dense", "hybrid"):
        rows[mode] = sum(hit_at(retriever.search(q["question"], 20, mode), q["gold_clause"]) for q in answerable)
    if reranker:
        t = time.perf_counter()
        rows["hybrid + rerank"] = sum(
            hit_at(reranker.rerank(q["question"], retriever.search(q["question"], 20), 5), q["gold_clause"])
            for q in answerable)
        print(f"rerank time per question: {1000 * (time.perf_counter() - t) / len(answerable):.0f} ms")
    print(f"\nretrieval hit@3 on {len(answerable)} answerable questions ({retriever.dense.backend} dense backend)")
    for mode, hits in rows.items():
        print(f"  {mode:<16} {hits:>3}/{len(answerable)}  {100 * hits / len(answerable):5.1f}%")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not (CORPUS / "facts.jsonl").exists():
        from corpus.build_corpus import main as build
        build(str(CORPUS))
    questions = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    retriever = HybridRetriever(load_corpus(CORPUS))
    reranker = None if args.no_rerank else load_reranker()
    retrieval = retrieval_eval(questions, retriever, reranker)
    if args.retrieval_only:
        return

    from rag.answer import Answerer
    answerer = Answerer(args.model)
    records, correct, refused_ok = [], 0, 0
    for q in questions:
        hits = retriever.search(q["question"], 20)
        hits = reranker.rerank(q["question"], hits, 5) if reranker else hits[:5]
        ans = answerer.answer(q["question"], hits)
        if q["answerable"]:
            ok = not ans.refused and q["gold_clause"] in ans.citations and value_in(ans.text, q["gold_value"])
            correct += ok
        else:
            ok = ans.refused
            refused_ok += ok
        records.append({**q, "answer": ans.text, "citations": ans.citations, "refused": ans.refused, "correct": ok})
    n_ans = sum(q["answerable"] for q in questions)
    n_un = len(questions) - n_ans
    print(f"\nanswer accuracy   {correct}/{n_ans}  {100 * correct / n_ans:.1f}%")
    print(f"correct refusals  {refused_ok}/{n_un}  {100 * refused_ok / n_un:.1f}%")
    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"retrieval": retrieval, "records": records}, indent=2), encoding="utf-8")
    print(f"details: {path}")


if __name__ == "__main__":
    main()
