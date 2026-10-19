from __future__ import annotations

import unittest

from echo_trace.methods.backward_search import search


RULES = [{
    "id": "office_from_workstation",
    "premises": [
        {"predicate": "uses", "args": ["?person", "?workstation"]},
        {"predicate": "located_in", "args": ["?workstation", "?building"]},
    ],
    "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]},
}]
TARGET = {"subject": "P1", "object": "B1", "relation": "office_location"}


class BackwardSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = [
            {"id": "m1", "text": "Person P1 uses workstation W1."},
            {"id": "m2", "text": "Workstation W1 is located in building B1."},
            {"id": "noise", "text": "Person P1 and building B1 appear in an unrelated maintenance note."},
        ]

    def test_two_verified_premises_complete_a_proof(self) -> None:
        result = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=20)
        self.assertEqual(result["completed_proofs"][0]["evidence_ids"], ["m1", "m2"])
        self.assertEqual(set(result["retrieved_ids"]), {"m1", "m2", "noise"})

    def test_missing_premise_is_unresolved_not_a_proof(self) -> None:
        result = search("P1 B1 office location", self.corpus[:1], target=TARGET, rules=RULES, budget=20)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(result["unresolved"])

    def test_hypotheses_have_no_memory_id_and_evidence_is_separate(self) -> None:
        result = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=20)
        hypotheses = [item for item in result["trace"] if item["source"] == "backward_rule"]
        self.assertEqual(hypotheses[0]["memory_id"], None)
        self.assertIn("m1", result["retrieved_ids"])

    def test_cycle_terminates(self) -> None:
        cyclic = [{
            "id": "cycle", "premises": [{"predicate": "needs", "args": ["?x", "?y"]}],
            "conclusion": {"predicate": "needs", "args": ["?x", "?y"]},
        }]
        result = search("needs P1", [], target={"subject": "P1", "object": "P1", "relation": "needs"}, rules=cyclic, budget=20)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(any(item["reason"] == "cyclic_rule_path" for item in result["unresolved"]))

    def test_zero_and_small_budgets_are_enforced(self) -> None:
        zero = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=0)
        small = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=1)
        self.assertEqual(zero["cost"]["budget_used"], 0)
        self.assertEqual(small["cost"]["budget_used"], 1)
        self.assertEqual(small["completed_proofs"], [])

    def test_lexical_hard_negative_is_not_verified(self) -> None:
        result = search("P1 B1 office location", [self.corpus[2]], target=TARGET, rules=None, budget=10)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(result["retrieved_ids"])
        self.assertFalse(any(item["reason"] == "parsed fact matches requested premise" for item in result["trace"]))

    def test_results_are_reproducible_and_ids_are_real(self) -> None:
        first = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=20, seed=3)
        second = search("P1 B1 office location", self.corpus, target=TARGET, rules=RULES, budget=20, seed=3)
        self.assertEqual(first, second)
        self.assertTrue(set(first["retrieved_ids"]).issubset({item["id"] for item in self.corpus}))


if __name__ == "__main__":
    unittest.main()
