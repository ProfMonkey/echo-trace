"""Run the 10k offline BM25 evidence-retrieval benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from echo_trace.bm25 import BM25Index
from benchmarks.synthetic_10k import SEED, build_benchmark, export_benchmark


def evaluate(
    memories: list[dict[str, str]],
    queries: list[dict[str, str]],
    truth: list[dict],
    top_ks: tuple[int, ...] = (5, 10, 20, 50, 100),
) -> dict:
    build_start = time.perf_counter()
    index = BM25Index(memories)
    index_build_seconds = time.perf_counter() - build_start
    query_results: dict[str, list[str]] = {}
    candidate_counts: list[int] = []
    query_seconds: list[float] = []
    max_k = max(top_ks)

    for query in queries:
        start = time.perf_counter()
        results, candidate_count = index.search_with_stats(query["text"], top_k=max_k)
        query_seconds.append(time.perf_counter() - start)
        candidate_counts.append(candidate_count)
        query_results[query["id"]] = [item.memory_id for item in results]

    def metrics_for(items: list[dict], k: int) -> dict[str, float]:
        recalls: list[float] = []
        path_hits: list[float] = []
        reciprocal_ranks: list[float] = []
        for item in items:
            ranked_ids = query_results[item["query_id"]][:k]
            ranked_set = set(ranked_ids)
            gold_ids = set(item["gold_evidence_ids"])
            recalls.append(len(ranked_set & gold_ids) / max(1, len(gold_ids)))
            path_hits.append(
                1.0
                if any(set(path).issubset(ranked_set) for path in item["gold_paths"])
                else 0.0
            )
            first_gold_rank = next(
                (rank for rank, memory_id in enumerate(ranked_ids, start=1)
                 if memory_id in gold_ids),
                None,
            )
            reciprocal_ranks.append(1.0 / first_gold_rank if first_gold_rank else 0.0)
        return {
            "evidence_recall": round(sum(recalls) / len(recalls), 4),
            "complete_path_hit_rate": round(sum(path_hits) / len(path_hits), 4),
            "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        }

    by_type: dict[str, dict] = {}
    for scenario_type in sorted({item["scenario_type"] for item in truth}):
        subset = [item for item in truth if item["scenario_type"] == scenario_type]
        by_type[scenario_type] = {
            f"@{k}": metrics_for(subset, k) for k in top_ks
        }

    overall = {f"@{k}": metrics_for(truth, k) for k in top_ks}
    sample_examples = []
    for scenario_type in ("direct", "multi_hop", "joint_evidence", "multiple_paths"):
        truth_item = next(item for item in truth if item["scenario_type"] == scenario_type)
        query = next(item for item in queries if item["id"] == truth_item["query_id"])
        sample_results, sample_candidates = index.search_with_stats(query["text"], top_k=10)
        sample_examples.append({
            "scenario_type": scenario_type,
            "query_id": query["id"],
            "query": query["text"],
            "candidate_count": sample_candidates,
            "gold_evidence_ids": truth_item["gold_evidence_ids"],
            "gold_paths": truth_item["gold_paths"],
            "top_10": [
                {"id": result.memory_id, "score": round(result.score, 4), "text": result.text}
                for result in sample_results
            ],
        })
    return {
        "benchmark": "echo-trace synthetic association-evidence retrieval",
        "seed": SEED,
        "corpus_size": len(memories),
        "query_count": len(queries),
        "scenario_count": len(truth),
        "scenario_type_counts": dict(Counter(item["scenario_type"] for item in truth)),
        "index_build_seconds": round(index_build_seconds, 6),
        "query_total_seconds": round(sum(query_seconds), 6),
        "mean_query_seconds": round(sum(query_seconds) / max(1, len(query_seconds)), 6),
        "mean_scored_candidates_per_query": round(
            sum(candidate_counts) / max(1, len(candidate_counts)), 2
        ),
        "top_ks": list(top_ks),
        "overall": overall,
        "by_scenario_type": by_type,
        "sample_examples": sample_examples,
        "interpretation": (
            "BM25 retrieval metrics only. complete_path_hit_rate means all labeled IDs "
            "for at least one path appeared in top-k; it does not validate logical entailment."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-size", type=int, default=10_000)
    parser.add_argument("--scenarios-per-type", type=int, default=50)
    parser.add_argument(
        "--export-dir", type=Path, default=None,
        help="optional directory to export memories.jsonl, queries.jsonl and truth.json",
    )
    parser.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args()

    memories, queries, truth = build_benchmark(
        corpus_size=args.corpus_size,
        scenarios_per_type=args.scenarios_per_type,
    )
    if args.export_dir:
        export_benchmark(args.export_dir, memories, queries, truth, seed=SEED)

    report = evaluate(memories, queries, truth)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")
        print(f"\n报告已写入：{args.report}")


if __name__ == "__main__":
    main()
