"""Compare BM25 and semantic retrieval on the same held-out questions."""

import argparse
import json
from pathlib import Path
import random

from dataset import REVISION, load_records
from rag import BM25Index, load_benchmark_corpus
from semantic import MODEL, SemanticIndex


ROOT = Path(__file__).resolve().parent


def first_rank(hits, gold_id):
    return next((rank for rank, hit in enumerate(hits, 1) if hit.id == gold_id), None)


def metrics(results, method):
    ranks = [row[method]["rank"] for row in results]
    return {
        "hit_rate": sum(rank is not None for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        "hits": sum(rank is not None for rank in ranks),
    }


def describe(hits, question):
    return {
        "rank": first_rank(hits, question["source_chunk"]),
        "top": [{"id": hit.id, "title": hit.title, "url": hit.url} for hit in hits],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Random sample of eligible test questions, seed=42")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_results.json")
    args = parser.parse_args()
    if args.k < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--k and --limit must be positive")

    chunks = load_benchmark_corpus()
    ids = {chunk.id for chunk in chunks}
    if len(ids) != len(chunks):
        raise RuntimeError("Duplicate chunk IDs in the corpus.")
    eligible = [row for row in load_records("qa_test.jsonl") if row["source_chunk"] in ids]
    questions = eligible
    if args.limit is not None and args.limit < len(eligible):
        questions = random.Random(42).sample(eligible, args.limit)
    if not questions:
        raise RuntimeError("No matching test questions.")
    print(f"Corpus: {len(chunks)} chunks; questions: {len(questions)}/{len(eligible)}; K={args.k}", flush=True)

    bm25 = BM25Index(chunks)
    semantic = SemanticIndex(chunks)
    dense_hits = semantic.search_many([row["question"] for row in questions], args.k)
    results = []
    for row, dense in zip(questions, dense_hits):
        sparse = bm25.search(row["question"], args.k)
        results.append({
            "id": row["id"],
            "question": row["question"],
            "reference_answer": row["answer"],
            "source_chunk": row["source_chunk"],
            "bm25": describe(sparse, row),
            "semantic": describe(dense, row),
        })

    report = {
        "dataset_revision": REVISION,
        "embedding_model": MODEL,
        "corpus_chunks": len(chunks),
        "eligible_questions": len(eligible),
        "questions": len(results),
        "k": args.k,
        "metrics": {method: metrics(results, method) for method in ("bm25", "semantic")},
        "results": results,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for method, values in report["metrics"].items():
        print(
            f"{method:9s} HitRate@{args.k}: {values['hit_rate']:.2%} "
            f"({values['hits']}/{len(results)}), MRR@{args.k}: {values['mrr']:.4f}"
        )
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
