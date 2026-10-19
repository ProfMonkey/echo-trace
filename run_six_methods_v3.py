"""V3: strict-access comparison; no method receives a corpus-wide fact index."""
from __future__ import annotations
import csv, json, time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmarks.synthetic_v3 import build_benchmark
from echo_trace.methods import backward_search, bm25_baseline, compositional, exploration_exploitation, graph_diffusion, spindle
from echo_trace.methods.common import prepare

ROOT = Path(__file__).resolve().parent
K_VALUES = (5, 10, 20, 50, 100)
METHODS = {"A_BM25": bm25_baseline, "B_GraphDiffusion": graph_diffusion, "C_Spindle": spindle,
           "D_BackwardSearch": backward_search, "E_ExploreExploit": exploration_exploitation,
           "F_Compositional": compositional}


def evaluate(ids, gold):
    chosen, required = set(ids), set(gold["gold_evidence_ids"])
    return {"evidence_recall": len(chosen & required) / len(required),
            "complete_path_hit": float(any(set(path) <= chosen for path in gold["gold_paths"])),
            "precision": len(chosen & required) / max(1, len(chosen))}


def _groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["scenario_type"], row["K"])].append(row)
    return grouped


def main(corpus_size=10_000, scenarios_per_type=5, out_dir=ROOT / "results" / "smoke_v3"):
    memories, queries, truth = build_benchmark(corpus_size, scenarios_per_type)
    t0 = time.perf_counter(); prepared = prepare(memories); preprocessing_sec = time.perf_counter() - t0
    truth_by_id, rows = {x["query_id"]: x for x in truth}, []
    for name, method in METHODS.items():
        for query in queries:
            gold = truth_by_id[query["id"]]
            for k in K_VALUES:
                # A fresh access gateway prevents one query/method from reusing
                # facts opened by a prior one.
                session = prepare(memories)
                t0 = time.perf_counter()
                result = method.search(session, query["target"], max_opened_memories=k)
                metrics = evaluate(result["retrieved_ids"], gold)
                rows.append({"method": name, "query_id": query["id"], "scenario_type": gold["scenario_type"], "K": k,
                             **metrics, "proof_success": float(bool(result["completed_proofs"])),
                             **result["cost"], "query_sec": time.perf_counter() - t0})
    summary = []
    for key, group in _groups(rows).items():
        entry = dict(zip(("method", "scenario_type", "K"), key))
        entry.update({metric: mean(x[metric] for x in group) for metric in
                      ("evidence_recall", "complete_path_hit", "precision", "proof_success", "opened_memories", "expansion_steps", "verification_calls", "query_sec")})
        summary.append(entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"version": "V3_strict_access", "preprocessing_sec": preprocessing_sec,
               "protocol": "Methods receive only a raw-text retrieval index; facts are parsed only after open(id).",
               "budget_definition": "each unique opened memory costs one unit; expansions/verifications are separately reported",
               "rows": rows, "summary": summary}
    (out_dir / "six_methods_v3.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "six_methods_v3.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f"V3 complete: preprocess={preprocessing_sec:.3f}s, rows={len(rows)}")


if __name__ == "__main__":
    main()
