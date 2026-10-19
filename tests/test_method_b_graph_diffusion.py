from __future__ import annotations

import unittest

from echo_trace.methods.graph_diffusion import search


RULES = [{
    "id": "workstation_location",
    "premises": [
        {"predicate": "uses", "args": ["?person", "?workstation"]},
        {"predicate": "located_in", "args": ["?workstation", "?building"]},
    ],
    "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]},
}]


class GraphDiffusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = [
            {"id": "m1", "text": "Person P0001 uses workstation W0001."},
            {"id": "m2", "text": "Workstation W0001 is located in building B0001."},
            {"id": "negative", "text": "Ticket T1 mentions person P0001 and building B0001, but establishes no relationship between them."},
            {"id": "noise", "text": "A routine inventory report."},
        ]
        self.target = {"subject": "P0001", "object": "B0001", "relation": "office_location"}

    def test_finds_and_verifies_two_hop_path_with_rule(self) -> None:
        result = search("P0001 B0001 office location", self.corpus, target=self.target, rules=RULES, budget=10)
        self.assertTrue({"m1", "m2"}.issubset(result["retrieved_ids"]))
        self.assertEqual(result["completed_proofs"][0]["evidence_ids"], ["m1", "m2"])
        self.assertTrue(any(item["source"] == "graph" for item in result["trace"]))

    def test_hard_negative_is_not_extracted_as_positive_relation(self) -> None:
        result = search("P0001 B0001", [self.corpus[2]], target=self.target, rules=RULES, budget=5)
        self.assertEqual(result["completed_proofs"], [])
        self.assertFalse(any(item["source"] == "graph" for item in result["trace"]))

    def test_same_input_is_reproducible(self) -> None:
        first = search("P0001 B0001", self.corpus, target=self.target, rules=RULES, budget=10, seed=9)
        second = search("P0001 B0001", self.corpus, target=self.target, rules=RULES, budget=10, seed=9)
        self.assertEqual(first, second)

    def test_zero_budget_does_not_expand(self) -> None:
        result = search("P0001 B0001", self.corpus, target=self.target, rules=RULES, budget=0)
        self.assertEqual(result["cost"]["budget_used"], 0)
        self.assertEqual(result["cost"]["expansion_steps"], 0)
        self.assertEqual(result["cost"]["retrieval_calls"], 0)

    def test_returned_ids_are_real_and_unique(self) -> None:
        result = search("P0001 B0001", self.corpus, target=self.target, rules=RULES, budget=10, initial_evidence_ids=["m1", "missing"])
        ids = result["retrieved_ids"]
        self.assertTrue(set(ids).issubset({item["id"] for item in self.corpus}))
        self.assertEqual(len(ids), len(set(ids)))

    def test_missing_middle_edge_cannot_create_proof(self) -> None:
        result = search("P0001 B0001", [self.corpus[0]], target=self.target, rules=RULES, budget=10)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(result["unresolved"])

    def test_small_budget_stops_before_unbounded_expansion(self) -> None:
        result = search("P0001 B0001", self.corpus, target=self.target, rules=RULES, budget=2)
        self.assertLessEqual(result["cost"]["budget_used"], 2)
        self.assertLessEqual(result["cost"]["expansion_steps"], 1)


if __name__ == "__main__":
    unittest.main()
