# Method G: Hybrid Backward-Compositional Evidence Search

## Research hypothesis

Method G combines three capabilities exposed by the V3.1 failure-boundary study:

- **A-style direct retrieval:** probe the target directly using raw-text lexical matches.
- **D-style backward reasoning:** when direct retrieval does not prove the target, derive missing premises from rules that could conclude the target.
- **F-style compositional proof state:** bind variables from opened evidence, preserve AND-premise requirements, and let the shared proof engine decide whether the target is actually entailed.

G adds an explicit relation-surface query layer to address the observed alias/paraphrase failure of the rule-guided methods. The surface list affects retrieval only. It does not assert facts and does not bypass proof verification.

## Why this is a new candidate rather than a guaranteed improvement

V3.1 showed that A was robust on the current alias and paraphrase settings, while D/F were more budget-efficient under high lexical interference but failed when the relation's canonical spelling was absent from raw text. That points to a concrete combination hypothesis: use A-like lexical discovery to recover candidate memories, then use backward proof states to decide what to retrieve next, and use F's verifier to validate the full evidence set.

The quantum-mechanics idea should be treated as an inspiration for **retrodiction**—reasoning from a desired outcome back to possible prerequisites—not as a claim that a quantum algorithm is being used. The implementation is a classical backward-chaining retrieval algorithm. A literal quantum-inspired component would require a separately specified mathematical mechanism and an ablation showing its benefit.

## Algorithm

1. Build the same raw-text token index used by V3.1. Do not parse corpus-wide facts.
2. Probe direct target evidence using canonical predicate spellings, supported aliases, and phrase variants. A small endpoint-only fallback is permitted only in this direct probe.
3. If no proof is available, enumerate the proof rules that can conclude the target. Each rule is an OR alternative; premises within a rule are AND requirements.
4. Search each premise using its relation surfaces and already-bound constants. Open a candidate before parsing it.
5. Unify only facts returned by the shared parser for opened memories. When a fact binds an intermediate variable, immediately prioritise the dependent next premise.
6. Round-robin alternative rules so one branch cannot always monopolise the budget.
7. After each newly opened memory, use the shared proof engine. Stop at the first verified proof or when the opening budget is exhausted.

## Strict-access and safety properties

- Only `PreparedCorpus.open()` supplies facts to the method.
- Candidate ranking uses raw text tokens only; it does not inspect `facts`, gold labels, or proof-path labels before opening a memory.
- Query variants are retrieval hints, never evidence.
- Canonical predicate aliases are applied by the shared parser only after opening.
- An incomplete premise set never counts as a proof.
- The method uses the same `max_opened_memories` budget as A-F. Expansion and verification calls remain separately reported.

## Initial tests

```bash
python -m unittest -v tests/test_method_g_hybrid_backward_compositional.py
python -m unittest -v tests/test_v2_contracts.py tests/test_v3_strict_access.py tests/test_v31_boundaries.py tests/test_method_g_hybrid_backward_compositional.py
```

## V3.1 comparison

Run a small smoke comparison first:

```bash
python run_method_g_v31.py --scenarios-per-type 1 --out-dir results/method_g_v31_smoke
```

Then run the full one-factor comparison:

```bash
python run_method_g_v31.py
```

The original six-method runner and its output remain unchanged. G's results are written separately to `results/method_g_v31/`.

## Required interpretation

Report proof success, evidence recall, any/all complete-path hit rate, false-proof rate, opened-memory count, expansion steps, verification calls, and runtime. Compare G against A-F on the same scenario/query/budget rows.

Ablations should separate:
1. G without relation-surface variants;
2. direct retrieval + backward subgoals without proof-state binding;
3. the full G method.

Do not claim a general semantic understanding from a hand-written alias list. Generalisation to unseen paraphrases requires a separate test set with held-out expressions.
