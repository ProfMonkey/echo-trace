"""Run V3.1 one-factor failure-boundary experiments without changing methods."""
from __future__ import annotations
import csv, json, time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmarks.synthetic_v31 import build_benchmark
from echo_trace.methods import backward_search, bm25_baseline, compositional, exploration_exploitation, graph_diffusion, spindle
from echo_trace.methods.common import prepare

ROOT = Path(__file__).resolve().parent
K_VALUES = (5, 10, 20, 50, 100)
METHODS = {"A_BM25": bm25_baseline, "B_GraphDiffusion": graph_diffusion, "C_Spindle": spindle,
           "D_BackwardSearch": backward_search, "E_ExploreExploit": exploration_exploitation, "F_Compositional": compositional}
CONFIGS = [("interference", x) for x in (0, 2, 4, 8, 16)] + [("bridge_ambiguity", x) for x in (1, 2, 4, 8)] + [("expression", x) for x in ("canonical", "alias", "paraphrase")] + [("pseudo_complete_path", x) for x in ("absent", "present")] + [("missing_evidence", x) for x in ("absent", "present")] + [("multiple_paths", x) for x in (1, 2, 4)]


def evaluate(ids, gold, proved):
    chosen, required, paths = set(ids), set(gold["gold_evidence_ids"]), gold["gold_paths"]
    valid = gold["has_valid_proof"]
    return {"evidence_recall": len(chosen & required) / len(required) if required else 0.0,
            "any_complete_path_hit": float(any(set(path) <= chosen for path in paths)),
            "all_complete_paths_hit": float(bool(paths) and all(set(path) <= chosen for path in paths)),
            "precision": len(chosen & required) / max(1, len(chosen)),
            "proof_success": float(bool(proved) and valid),
            "false_proof": float(bool(proved) and not valid)}


def main(corpus_size=10_000, scenarios_per_type=5, out_dir=ROOT / "results" / "v31"):
    rows, preps = [], []
    for variable, level in CONFIGS:
        memories, queries, truth = build_benchmark(variable=variable, level=level, corpus_size=corpus_size, scenarios_per_type=scenarios_per_type)
        t0 = time.perf_counter(); prepared = prepare(memories); preps.append(time.perf_counter() - t0)
        truth_by_id = {x["query_id"]: x for x in truth}
        for name, method in METHODS.items():
            for query in queries:
                gold = truth_by_id[query["id"]]
                for k in K_VALUES:
                    prepared.opened_facts.clear()  # a fresh strict-access session, same text index
                    t0 = time.perf_counter(); result = method.search(prepared, query["target"], max_opened_memories=k)
                    metrics = evaluate(result["retrieved_ids"], gold, result["completed_proofs"])
                    rows.append({"variable": variable, "level": level, "method": name, "query_id": query["id"], "scenario_type": gold["scenario_type"], "K": k, **metrics, **result["cost"], "query_sec": time.perf_counter() - t0})
    keys = ("variable", "level", "method", "scenario_type", "K")
    grouped = defaultdict(list)
    for row in rows: grouped[tuple(row[k] for k in keys)].append(row)
    fields = ("evidence_recall", "any_complete_path_hit", "all_complete_paths_hit", "precision", "proof_success", "false_proof", "opened_memories", "expansion_steps", "verification_calls", "query_sec")
    summary = [{**dict(zip(keys, key)), **{f: mean(x[f] for x in group) for f in fields}} for key, group in grouped.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"version": "V3.1_failure_boundaries", "configs": CONFIGS, "preprocessing_sec_mean": mean(preps),
               "protocol": "one manipulated variable per corpus; only opened memories are parsed; no method-specific tuning", "rows": rows, "summary": summary}
    (out_dir / "v31_failure_boundaries.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "v31_failure_boundaries.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f"V3.1 complete: {len(CONFIGS)} configs, {len(rows)} rows")


if __name__ == "__main__":
    main()
