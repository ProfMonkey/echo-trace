"""Compare Method G with the six unchanged V3.1 baselines.

The original run_six_methods_v31.py remains unchanged and reproduces the
six-method baseline. This runner adds G as a seventh method in a separate
output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmarks.synthetic_v31 import build_benchmark
from echo_trace.methods import hybrid_backward_compositional
from echo_trace.methods.common import prepare
from run_six_methods_v31 import CONFIGS, K_VALUES, METHODS as BASE_METHODS, evaluate

ROOT = Path(__file__).resolve().parent
METHODS = {
    **BASE_METHODS,
    "G_HybridBackwardCompositional": hybrid_backward_compositional,
}


def main(
    corpus_size: int = 10_000,
    scenarios_per_type: int = 5,
    out_dir: Path = ROOT / "results" / "method_g_v31",
) -> None:
    rows: list[dict] = []
    preprocess_seconds: list[float] = []

    for variable, level in CONFIGS:
        memories, queries, truth = build_benchmark(
            variable=variable,
            level=level,
            corpus_size=corpus_size,
            scenarios_per_type=scenarios_per_type,
        )
        start = time.perf_counter()
        prepared = prepare(memories)
        preprocess_seconds.append(time.perf_counter() - start)
        truth_by_id = {item["query_id"]: item for item in truth}

        for method_name, method in METHODS.items():
            for query in queries:
                gold = truth_by_id[query["id"]]
                for k in K_VALUES:
                    # Reuse only the raw-text index. Every method/K receives a
                    # fresh opened-memory fact store, preserving strict access.
                    prepared.opened_facts.clear()
                    start = time.perf_counter()
                    result = method.search(
                        prepared, query["target"], max_opened_memories=k
                    )
                    metrics = evaluate(
                        result["retrieved_ids"], gold, result["completed_proofs"]
                    )
                    rows.append({
                        "variable": variable,
                        "level": level,
                        "method": method_name,
                        "query_id": query["id"],
                        "scenario_type": gold["scenario_type"],
                        "K": k,
                        **metrics,
                        **result["cost"],
                        "query_sec": time.perf_counter() - start,
                    })

    group_keys = ("variable", "level", "method", "scenario_type", "K")
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)

    metric_fields = (
        "evidence_recall",
        "any_complete_path_hit",
        "all_complete_paths_hit",
        "precision",
        "proof_success",
        "false_proof",
        "opened_memories",
        "expansion_steps",
        "verification_calls",
        "query_sec",
    )
    summary = []
    for key, group in grouped.items():
        entry = dict(zip(group_keys, key))
        entry.update({field: mean(item[field] for item in group) for field in metric_fields})
        summary.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "V3.1_method_G_comparison",
        "methods": list(METHODS),
        "configs": CONFIGS,
        "preprocessing_sec_mean": mean(preprocess_seconds),
        "protocol": (
            "Same V3.1 configs, seeds, queries and budgets for A-F and G. "
            "Only opened memories are parsed; original six-method runner and "
            "results remain unchanged."
        ),
        "rows": rows,
        "summary": summary,
    }
    json_path = out_dir / "method_g_v31_comparison.json"
    csv_path = out_dir / "method_g_v31_comparison.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(f"Method G comparison complete: {len(CONFIGS)} configs, {len(rows)} rows")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-size", type=int, default=10_000)
    parser.add_argument("--scenarios-per-type", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "method_g_v31")
    args = parser.parse_args()
    main(args.corpus_size, args.scenarios_per_type, args.out_dir)
