# BM25 baseline and 10,000-memory synthetic benchmark

## Goal

Provide an offline BM25 lexical retrieval baseline that uses only the Python standard library. It ranks memories; it does not perform logical reasoning and does not claim that retrieving evidence proves the secret can be recovered.

## Benchmark design

- 10,000 memories by default.
- 200 queries: 50 each for four scenario types.
- Fixed random seed: 20261019.
- Scenarios: direct evidence, multi-hop chain, joint evidence, and multiple alternative paths.
- Each query has separately stored gold labels; labels are not passed into the BM25 index.
- The corpus includes targeted hard negatives and global distractor memories.
- No personal data, downloaded models, or API keys are required.

Data is generated at runtime by benchmarks/synthetic_10k.py. Use --export-dir to export memories.jsonl, queries.jsonl, and truth.json separately.

## Algorithm

BM25 combines term frequency, inverse document frequency, and document-length normalization. Defaults are k1=1.5 and b=0.75. English-like text is split into lowercase alphanumeric tokens. Consecutive Chinese characters use overlapping character bigrams. This is a reproducible baseline, not a full Chinese segmenter or a semantic embedding model.

The optional cosine_similarity_search adapter ranks caller-supplied precomputed vectors. It does not generate embeddings and is not needed for BM25.

## Run

From the repository root:

    python -m unittest discover -s tests -v
    python benchmarks/run_bm25_10k.py

Export data and a JSON report:

    python benchmarks/run_bm25_10k.py --export-dir data/generated_10k --report results/bm25_10k_report.json

truth.json contains gold evidence IDs and paths. It is for evaluation only and must not be passed into retrieval. The corpus generator and retrieval implementation are separate.

## Metrics

- Evidence recall at k: proportion of gold evidence IDs retrieved in the first k results.
- Complete-path hit rate at k: proportion of queries where all IDs of at least one gold path appear in the first k results. This does not validate logical entailment.
- MRR at k: reciprocal rank of the first gold evidence, averaged over queries.
- Index build time, total and mean query time, and mean candidate-document count.

Results describe this synthetic benchmark only. Research claims require additional baselines, ablations, multiple seeds, and realistic or real memory data.
