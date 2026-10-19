import unittest
from benchmarks.synthetic_v31 import build_benchmark
from echo_trace.methods import compositional
from echo_trace.methods.common import prepare


class V31BoundaryTests(unittest.TestCase):
    def test_missing_evidence_never_proves(self):
        memories, queries, truth = build_benchmark(variable="missing_evidence", level="present", corpus_size=10_000, scenarios_per_type=1)
        prepared = prepare(memories)
        for query, gold in zip(queries, truth):
            prepared.opened_facts.clear()
            result = compositional.search(prepared, query["target"], max_opened_memories=100)
            self.assertFalse(gold["has_valid_proof"])
            self.assertFalse(result["completed_proofs"])

    def test_multiple_paths_are_recorded(self):
        _, _, truth = build_benchmark(variable="multiple_paths", level=4, corpus_size=10_000, scenarios_per_type=1)
        self.assertEqual(len(next(x for x in truth if x["scenario_type"] == "workstation_path")["gold_paths"]), 4)

    def test_alias_text_preserves_canonical_opened_facts(self):
        memories, _, _ = build_benchmark(variable="expression", level="alias", corpus_size=10_000, scenarios_per_type=1)
        uses_memory = next(m for m in memories if m["facts"][0]["predicate"] == "uses")
        self.assertIn("operates", uses_memory["text"])
        self.assertEqual(uses_memory["facts"][0]["predicate"], "uses")


if __name__ == "__main__":
    unittest.main()
