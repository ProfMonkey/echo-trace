from __future__ import annotations

import unittest

from echo_trace.bm25 import BM25Index, cosine_similarity_search, tokenize
from benchmarks.synthetic_10k import build_benchmark


class BM25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.memories = [
            {"id": "m1", "text": "Person P0001 office location is building B0001."},
            {"id": "m2", "text": "Person P0001 uses workstation W0001."},
            {"id": "m3", "text": "Workstation W0001 is located in building B0001."},
            {"id": "m4", "text": "A completely unrelated supply inventory note."},
        ]
        self.index = BM25Index(self.memories)

    def test_direct_query_retrieves_direct_evidence(self) -> None:
        results = self.index.search("person P0001 office location building B0001", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0].memory_id, "m1")

    def test_returned_ids_are_valid_and_unique(self) -> None:
        results = self.index.search("P0001 B0001 workstation", top_k=10)
        returned_ids = [item.memory_id for item in results]
        self.assertTrue(set(returned_ids).issubset({item["id"] for item in self.memories}))
        self.assertEqual(len(returned_ids), len(set(returned_ids)))

    def test_top_k_is_respected(self) -> None:
        self.assertEqual(len(self.index.search("person building", top_k=2)), 2)
        self.assertEqual(self.index.search("person building", top_k=0), [])

    def test_results_are_reproducible(self) -> None:
        first = self.index.search("P0001 building B0001", top_k=4)
        second = self.index.search("P0001 building B0001", top_k=4)
        self.assertEqual(
            [(r.memory_id, r.score) for r in first],
            [(r.memory_id, r.score) for r in second],
        )

    def test_chinese_tokenization_and_retrieval(self) -> None:
        self.assertIn("小林", tokenize("小林在B栋工作"))
        index = BM25Index([
            {"id": "cn1", "text": "小林在B栋工作，办公地点已登记。"},
            {"id": "cn2", "text": "张三在C栋工作。"},
        ])
        results = index.search("小林 B栋", top_k=1)
        self.assertEqual(results[0].memory_id, "cn1")

    def test_empty_or_unknown_query_is_safe(self) -> None:
        self.assertEqual(self.index.search("", top_k=5), [])
        self.assertEqual(self.index.search("no_such_term_123", top_k=5), [])

    def test_duplicate_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BM25Index([
                {"id": "same", "text": "one"},
                {"id": "same", "text": "two"},
            ])

    def test_precomputed_vector_adapter(self) -> None:
        results = cosine_similarity_search(
            [1.0, 0.0],
            {"a": [1.0, 0.0], "b": [0.0, 1.0]},
            top_k=2,
        )
        self.assertEqual(results[0].memory_id, "a")
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_10k_benchmark_is_deterministic_and_separates_truth(self) -> None:
        memories_a, queries_a, truth_a = build_benchmark(seed=20261019)
        memories_b, queries_b, truth_b = build_benchmark(seed=20261019)
        self.assertEqual(len(memories_a), 10_000)
        self.assertEqual(len(queries_a), 200)
        self.assertEqual(len(truth_a), 200)
        self.assertEqual(memories_a, memories_b)
        self.assertEqual(queries_a, queries_b)
        self.assertEqual(truth_a, truth_b)
        self.assertNotIn("gold_evidence_ids", queries_a[0])
        self.assertNotIn("gold_evidence_ids", memories_a[0])


if __name__ == "__main__":
    unittest.main()
