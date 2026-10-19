from __future__ import annotations

import unittest

from echo_trace.methods import hybrid_backward_compositional as method_g
from echo_trace.methods.common import prepare


class HybridBackwardCompositionalTests(unittest.TestCase):
    def test_direct_alias_fact_proves_at_k_one(self) -> None:
        prepared = prepare([{"id": "direct", "text": "office_at(P1, B1)"}])
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "office_location"},
            max_opened_memories=1,
        )
        self.assertTrue(result["completed_proofs"])
        self.assertEqual(result["completed_proofs"][0], ["direct"])
        self.assertEqual(result["cost"]["opened_memories"], 1)

    def test_two_hop_aliases_are_found_by_backward_binding(self) -> None:
        corpus = [
            {"id": "u", "text": "operates(P1, W1)"},
            {"id": "l", "text": "situated_at(W1, B1)"},
        ]
        prepared = prepare(corpus)
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "office_location"},
            max_opened_memories=2,
        )
        self.assertTrue(result["completed_proofs"])
        self.assertEqual(set(result["completed_proofs"][0]), {"u", "l"})
        self.assertEqual(set(prepared.opened_facts), set(result["retrieved_ids"]))

    def test_joint_evidence_aliases_prove_only_after_all_three_premises(self) -> None:
        corpus = [
            {"id": "project", "text": "works_on(P1, J1)"},
            {"id": "badge", "text": "carries_badge(P1, C1)"},
            {"id": "grant", "text": "grants_entry(J1, C1, B1)"},
        ]
        prepared = prepare(corpus)
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "authorized_access"},
            max_opened_memories=3,
        )
        self.assertTrue(result["completed_proofs"])
        self.assertEqual(set(result["completed_proofs"][0]), {"project", "badge", "grant"})
        self.assertEqual(result["cost"]["opened_memories"], 3)

    def test_missing_premise_does_not_prove_target(self) -> None:
        prepared = prepare([{"id": "u", "text": "operates(P1, W1)"}])
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "office_location"},
            max_opened_memories=10,
        )
        self.assertEqual(result["completed_proofs"], [])
        self.assertEqual(set(prepared.opened_facts), set(result["retrieved_ids"]))

    def test_distractors_do_not_break_a_grounded_two_hop_path_at_k_ten(self) -> None:
        corpus = []
        for index in range(8):
            corpus.append({"id": f"D{index:02d}", "text": f"uses(P1, WX{index})"})
            corpus.append({"id": f"N{index:02d}", "text": f"located_in(LX{index}, B1)"})
        corpus.extend([
            {"id": "ZTRUE1", "text": "uses(P1, W1)"},
            {"id": "ZTRUE2", "text": "located_in(W1, B1)"},
        ])
        prepared = prepare(corpus)
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "office_location"},
            max_opened_memories=10,
        )
        self.assertTrue(result["completed_proofs"])
        self.assertEqual(set(result["completed_proofs"][0]), {"ZTRUE1", "ZTRUE2"})
        self.assertLessEqual(result["cost"]["opened_memories"], 10)

    def test_zero_budget_never_opens_or_proves(self) -> None:
        prepared = prepare([
            {"id": "u", "text": "operates(P1, W1)"},
            {"id": "l", "text": "situated_at(W1, B1)"},
        ])
        result = method_g.search(
            prepared,
            {"subject": "P1", "object": "B1", "relation": "office_location"},
            max_opened_memories=0,
        )
        self.assertEqual(result["completed_proofs"], [])
        self.assertEqual(result["retrieved_ids"], [])
        self.assertEqual(prepared.opened_facts, {})


if __name__ == "__main__":
    unittest.main()
