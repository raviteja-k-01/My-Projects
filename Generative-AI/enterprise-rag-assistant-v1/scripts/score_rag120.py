"""Score hybrid retrieval on the 120-question benchmark. Offline, no API calls.

    python -m scripts.score_rag120
    python -m scripts.score_rag120 --keyword   # also scores BM25 alone (needs data/bm25)

Questions with no answer in the policies are not scored: they have no correct passage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

DATA = Path("data/evaluation")
DATASET = DATA / "rag_eval_120.jsonl"
ANSWER_KEY = DATA / "rag120_answer_key.jsonl"
RESULTS = DATA / "rag120_retrieval_results.jsonl"
KS = (1, 3, 5, 10)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_rankings(path: Path, questions: dict[str, str]) -> dict[str, list[str]]:
    """Read saved rankings, rejecting any saved for a different question text."""
    rankings = {}
    for row in read_jsonl(path):
        qid = row["question_id"]
        if row["question_sha256"] != hashlib.sha256(questions[qid].encode("utf-8")).hexdigest():
            raise ValueError(f"{qid}: question text changed after retrieval")
        if qid in rankings:
            raise ValueError(f"{qid}: duplicate result")
        rankings[qid] = row["retrieved_chunk_ids"]
    return rankings


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def score(key: list[dict], rankings: dict[str, list[str]], split: str | None = None) -> dict:
    """Hit@k, MRR@10, and how often every fact of a multi-fact question was found."""
    rows = [r for r in key if r["type"] != "unanswerable" and split in (None, r["split"])]
    hits = dict.fromkeys(KS, 0)
    reciprocal, multi, multi_found, missed = 0.0, 0, 0, []
    for row in rows:
        top = rankings[row["question_id"]][:10]
        correct = {cid for fact in row["correct_passages"] for cid in fact}
        rank = next((i for i, cid in enumerate(top, 1) if cid in correct), None)
        if rank is None:
            missed.append(row["question_id"])
        else:
            reciprocal += 1 / rank
            for k in KS:
                hits[k] += rank <= k
        if len(row["correct_passages"]) > 1 and row["type"] == "answerable":
            multi += 1
            multi_found += all(set(fact) & set(top) for fact in row["correct_passages"])
    return {"questions": len(rows), "hits": hits, "mrr": reciprocal / len(rows),
            "multi_fact": multi, "multi_fact_found": multi_found, "missed": missed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keyword", action="store_true", help="also score BM25 alone")
    args = parser.parse_args()
    questions = {row["question_id"]: row["question"] for row in read_jsonl(DATASET)}
    key = read_jsonl(ANSWER_KEY)
    runs = {"Hybrid (vector + BM25 + RRF)": load_rankings(RESULTS, questions)}
    if args.keyword:
        from src.indexing.bm25_index import BM25Index

        index = BM25Index()
        index.load()
        runs["BM25 only"] = {
            qid: [hit["chunk"]["chunk_id"] for hit in index.search(text, limit=10)]
            for qid, text in questions.items()
        }
    for name, rankings in runs.items():
        print(name)
        for label, split in (("All", None), ("Held-out", "test"), ("Development", "dev")):
            r = score(key, rankings, split)
            n, top10 = r["questions"], r["hits"][10]
            low, high = wilson_interval(top10, n)
            print(f"  {label:12s} Hit@10 {top10}/{n} = {top10 / n:.1%} (95% CI {low:.0%}-{high:.0%})  "
                  f"Hit@5 {r['hits'][5] / n:.1%}  Hit@1 {r['hits'][1] / n:.1%}  MRR {r['mrr']:.2f}  "
                  f"all facts found {r['multi_fact_found']}/{r['multi_fact']}")


if __name__ == "__main__":
    main()
