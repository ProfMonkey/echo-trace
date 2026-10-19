# echo-trace

Discovering overlooked association evidence for reliable selective forgetting in AI memory systems.

## V3 strict-access experiment

V3 prevents fact-index leakage: every method may retrieve only raw-text candidate IDs and can parse facts only after opening a memory.

```bash
python run_six_methods_v3.py
python -m unittest -v tests/test_v2_contracts.py tests/test_v3_strict_access.py
```

The V3 smoke result CSV is in `results/smoke_v3/`.

## V3.1 failure-boundary experiment

V3.1 keeps all six methods unchanged and varies exactly one difficulty factor at a time: distractor count, bridge ambiguity, expression shift, pseudo-complete paths, missing evidence, and independent valid paths. It uses the same 10,000-memory corpus size, seed, and budgets for every method.

```bash
python run_six_methods_v31.py
python -m unittest -v tests/test_v2_contracts.py tests/test_v3_strict_access.py tests/test_v31_boundaries.py
```

Aggregated results are in `results/v31/v31_failure_boundaries.csv`. The reproducible report is `V31_RESULTS_SUMMARY.md`.


## Method G: hybrid backward-compositional search

Method G is an experimental seventh candidate. It combines direct lexical retrieval, relation-surface query variants, backward subgoal generation, and the shared proof engine. The original six-method baseline and its outputs remain unchanged.

Run its focused tests:

```bash
python -m unittest -v tests/test_method_g_hybrid_backward_compositional.py
```

Run a small comparison first, then the full V3.1 boundary suite:

```bash
python run_method_g_v31.py --scenarios-per-type 1 --out-dir results/method_g_v31_smoke
python run_method_g_v31.py
```

See `docs/method_g_hybrid_backward_compositional.md` for the hypothesis, strict-access constraints, and interpretation limits.
