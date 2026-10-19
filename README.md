# echo-trace

Discovering overlooked association evidence for reliable selective forgetting in AI memory systems.

## V3 strict-access experiment

V3 prevents fact-index leakage: every method may retrieve only raw-text candidate IDs and can parse facts only after opening a memory.

```bash
python run_six_methods_v3.py
python -m unittest -v tests/test_v2_contracts.py tests/test_v3_strict_access.py
```

The V3 smoke result CSV is in results/smoke_v3/.
