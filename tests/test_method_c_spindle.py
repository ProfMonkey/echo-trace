from __future__ import annotations

import unittest

from echo_trace.methods.spindle import search


RULES = [
    {"id": "transitive_location", "premises": [
        {"predicate": "located_in", "args": ["?x", "?y"]},
        {"predicate": "located_in", "args": ["?y", "?z"]},
    ], "conclusion": {"predicate": "located_in", "args": ["?x", "?z"]}},
    {"id": "office_from_workstation", "premises": [
        {"predicate": "uses", "args": ["?person", "?station"]},
        {"predicate": "located_in", "args": ["?station", "?building"]},
    ], "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]}},
]
TARGET = {"subject": "A", "object": "B", "relation": "office_location"}


class SpindleTests(unittest.TestCase):
    def test_four_node_chain_is_bridged_and_proved(self) -> None:
        corpus = [
            {"id": "m1", "text": "Person A uses workstation M1."},
            {"id": "m2", "text": "Workstation M1 is located in building M2."},
            {"id": "m3", "text": "Workstation M2 is located in building B."},
        ]
        result = search("A office location B", corpus, target=TARGET, rules=RULES, budget=12)
        self.assertEqual(set(result["retrieved_ids"]), {"m1", "m2", "m3"})
        self.assertTrue(result["completed_proofs"])
        self.assertTrue(any(path["nodes"] == ["A", "M1", "M2", "B"]
                            for item in result["unresolved"]
                            for path in item.get("candidate_paths", [])))

    def test_retains_multiple_bridge_paths(self) -> None:
        corpus = [
            {"id": "a1", "text": "Person A uses workstation X."},
            {"id": "a2", "text": "Person A uses workstation Y."},
            {"id": "b1", "text": "Workstation X is located in building B."},
            {"id": "b2", "text": "Workstation Y is located in building B."},
        ]
        result = search("A office location B", corpus, target=TARGET, rules=RULES, budget=12)
        paths = [path for item in result["unresolved"] for path in item.get("candidate_paths", [])]
        self.assertGreaterEqual(len(paths), 2)
        evidence_sets = {tuple(sorted(path["evidence_ids"])) for path in paths}
        self.assertIn(("a1", "b1"), evidence_sets)
        self.assertIn(("a2", "b2"), evidence_sets)

    def test_missing_bridge_is_never_fabricated(self) -> None:
        corpus = [
            {"id": "m1", "text": "Person A uses workstation M1."},
            {"id": "m2", "text": "Workstation M2 is located in building B."},
        ]
        result = search("A office location B", corpus, target=TARGET, rules=RULES, budget=10)
        self.assertNotIn("Ghost", str(result))
        self.assertFalse(result["completed_proofs"])
        self.assertTrue(set(result["retrieved_ids"]).issubset({"m1", "m2"}))

    def test_cycles_terminate_with_bounded_budget(self) -> None:
        corpus = [
            {"id": "m1", "text": "Person A uses workstation X."},
            {"id": "m2", "text": "Workstation X is located in building Y."},
            {"id": "m3", "text": "Workstation Y is located in building X."},
            {"id": "m4", "text": "Workstation Z is located in building B."},
        ]
        result = search("A office location B", corpus, target=TARGET, rules=RULES, budget=8)
        self.assertLessEqual(result["cost"]["budget_used"], 8)
        self.assertLessEqual(result["cost"]["expansion_steps"], 8)
        self.assertFalse(result["completed_proofs"])

    def test_zero_budget_and_missing_target_are_clear(self) -> None:
        corpus = [{"id": "m1", "text": "Person A uses workstation X."}]
        zero = search("A B", corpus, target=TARGET, budget=0)
        missing = search("A B", corpus, budget=4)
        self.assertEqual(zero["cost"]["retrieval_calls"], 0)
        self.assertIn("budget exhausted", zero["unresolved"][0]["reason"])
        self.assertIn("explicit target", missing["unresolved"][0]["reason"])

    def test_ids_and_results_are_reproducible(self) -> None:
        corpus = [
            {"id": "m1", "text": "Person A uses workstation X."},
            {"id": "m2", "text": "Workstation X is located in building B."},
        ]
        first = search("A office location B", corpus, target=TARGET, rules=RULES, budget=8, seed=7)
        second = search("A office location B", corpus, target=TARGET, rules=RULES, budget=8, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first["retrieved_ids"]), len(set(first["retrieved_ids"])))
        self.assertTrue(set(first["retrieved_ids"]).issubset({"m1", "m2"}))

    def test_unverified_path_is_not_a_proof(self) -> None:
        corpus = [
            {"id": "m1", "text": "Person A uses workstation X."},
            {"id": "m2", "text": "Workstation X is located in building B."},
        ]
        result = search("A office location B", corpus, target=TARGET, budget=8)
        self.assertFalse(result["completed_proofs"])
        self.assertTrue(any(item.get("candidate_paths") for item in result["unresolved"]))


if __name__ == "__main__":
    unittest.main()
