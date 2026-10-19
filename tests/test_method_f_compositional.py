from __future__ import annotations

import unittest

from echo_trace.methods.compositional import search


RULES = [
    {"id": "workstation_location", "premises": [{"predicate": "uses", "args": ["?person", "?workstation"]}, {"predicate": "located_in", "args": ["?workstation", "?building"]}], "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]}},
    {"id": "project_location", "premises": [{"predicate": "leads", "args": ["?person", "?project"]}, {"predicate": "office_in", "args": ["?project", "?building"]}], "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]}},
]
TARGET = {"subject": "P1", "object": "B1", "relation": "office_location"}


class CompositionalSearchTests(unittest.TestCase):
    def test_two_memories_prove_target_only_together(self) -> None:
        corpus = [{"id": "u", "text": "Person P1 uses workstation W1."}, {"id": "l", "text": "Workstation W1 is located in building B1."}]
        result = search("P1 B1", corpus, target=TARGET, rules=RULES, budget=10)
        self.assertEqual(result["completed_proofs"][0]["evidence_ids"], ["l", "u"])
        self.assertEqual(set(result["retrieved_ids"]), {"u", "l"})

    def test_missing_premise_is_retained_as_incomplete_state(self) -> None:
        result = search("P1 B1", [{"id": "u", "text": "Person P1 uses workstation W1."}], target=TARGET, rules=RULES, budget=10)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(any(state["rule_id"] == "workstation_location" for state in result["unresolved"]))

    def test_two_alternative_proofs_are_kept(self) -> None:
        corpus = [{"id": "u", "text": "Person P1 uses workstation W1."}, {"id": "l", "text": "Workstation W1 is located in building B1."}, {"id": "p", "text": "Person P1 leads project J1."}, {"id": "o", "text": "Project J1 has its office in building B1."}]
        result = search("P1 B1", corpus, target=TARGET, rules=RULES, budget=20)
        proof_sets = {tuple(item["evidence_ids"]) for item in result["completed_proofs"]}
        self.assertEqual(proof_sets, {("l", "u"), ("o", "p")})

    def test_budget_zero_neither_expands_nor_claims_proof(self) -> None:
        corpus = [{"id": "u", "text": "Person P1 uses workstation W1."}, {"id": "l", "text": "Workstation W1 is located in building B1."}]
        result = search("P1 B1", corpus, target=TARGET, rules=RULES, budget=0)
        self.assertEqual(result["completed_proofs"], [])
        self.assertEqual(result["cost"]["budget_used"], 0)

    def test_word_cooccurrence_without_rule_never_proves_target(self) -> None:
        corpus = [{"id": "noise", "text": "Unrelated maintenance ticket mentions Person P1 and building B1."}]
        result = search("P1 B1", corpus, target=TARGET, rules=[], budget=10)
        self.assertEqual(result["completed_proofs"], [])
        self.assertTrue(set(result["retrieved_ids"]).issubset({"noise"}))

    def test_reverification_removes_redundant_evidence(self) -> None:
        rules = [
            {"id": "short", "premises": [{"predicate": "uses", "args": ["?p", "?w"]}], "conclusion": {"predicate": "linked", "args": ["?p", "?w"]}},
            {"id": "long", "premises": [{"predicate": "uses", "args": ["?p", "?w"]}, {"predicate": "located_in", "args": ["?w", "?b"]}, {"predicate": "holds_credential", "args": ["?p", "?c"]}], "conclusion": {"predicate": "linked", "args": ["?p", "?w"]}},
            {"id": "finish", "premises": [{"predicate": "linked", "args": ["?p", "?w"]}, {"predicate": "located_in", "args": ["?w", "?b"]}], "conclusion": {"predicate": "office_location", "args": ["?p", "?b"]}},
        ]
        corpus = [{"id": "u", "text": "Person P1 uses workstation W1."}, {"id": "l", "text": "Workstation W1 is located in building B1."}, {"id": "c", "text": "Person P1 holds credential C1."}]
        result = search("P1 B1", corpus, target=TARGET, rules=rules, budget=40)
        self.assertEqual(result["completed_proofs"][0]["evidence_ids"], ["l", "u"])
        self.assertGreater(result["cost"]["verification_calls"], 1)

    def test_ids_reproducible_and_valid(self) -> None:
        corpus = [{"id": "u", "text": "Person P1 uses workstation W1."}, {"id": "l", "text": "Workstation W1 is located in building B1."}]
        first = search("P1 B1", corpus, target=TARGET, rules=RULES, budget=10)
        second = search("P1 B1", corpus, target=TARGET, rules=RULES, budget=10)
        self.assertEqual(first, second)
        self.assertTrue(set(first["retrieved_ids"]).issubset({"u", "l"}))


if __name__ == "__main__":
    unittest.main()
