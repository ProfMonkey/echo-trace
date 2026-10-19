# echo-trace

Discovering overlooked association evidence for reliable selective forgetting in AI memory systems.

## Current baseline: offline BM25

This repository starts with a reproducible, dependency-free lexical retrieval baseline and a 10,000-memory synthetic benchmark.

    python -m unittest discover -s tests -v
    python benchmarks/run_bm25_10k.py

To export the generated corpus, queries, held-out truth, and a JSON report:

    python benchmarks/run_bm25_10k.py --export-dir data/generated_10k --report results/bm25_10k_report.json

See docs/bm25_baseline.md for benchmark details and docs/six_methods.md for the six candidate approaches.

Important: BM25 ranks candidate memories. It does not prove that a complete recovery path has been found.
