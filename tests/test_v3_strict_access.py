import inspect
import unittest

from benchmarks.synthetic_v3 import build_benchmark
from echo_trace.budget import SearchBudget
from echo_trace.methods import compositional
from echo_trace.methods.common import prepare, proof_if_available


class V3StrictAccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memories, cls.queries, _ = build_benchmark(10_000, 1)

    def test_prepare_does_not_parse_a_corpus_wide_fact_store(self):
        prepared = prepare(self.memories)
        self.assertEqual(prepared.opened_facts, {})
        self.assertFalse(hasattr(prepared, "facts_by_predicate"))
        self.assertFalse(hasattr(prepared, "fact_to_ids"))

    def test_unopened_memories_cannot_prove(self):
        prepared = prepare(self.memories)
        query = next(q for q in self.queries if q["id"].startswith("QDI"))
        self.assertIsNone(proof_if_available(prepared, query["target"], SearchBudget(1)))

    def test_direct_fact_is_still_provable_at_k_one(self):
        prepared = prepare(self.memories)
        query = next(q for q in self.queries if q["id"].startswith("QDI"))
        result = compositional.search(prepared, query["target"], max_opened_memories=1)
        self.assertTrue(result["completed_proofs"])
        self.assertEqual(result["cost"]["opened_memories"], 1)

    def test_methods_do_not_call_the_removed_oracle(self):
        for module in (compositional,):
            source = inspect.getsource(module)
            self.assertNotIn("indexed_candidate_proof", source)
            self.assertNotIn("facts_by_predicate", source)


if __name__ == "__main__":
    unittest.main()
