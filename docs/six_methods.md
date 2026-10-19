# Six candidate methods for association-evidence discovery

Research goal: discover, under a limited retrieval budget, memory evidence that ordinary retrieval may overlook but that can restore a target through association reasoning. These are candidate methods to test, not claims of originality or superiority.

## Shared mathematical task

- Memory collection D = {e1, ..., en}.
- Target condition q.
- Budget B includes retrieval, expansion, and verification costs.
- F_q(C) indicates whether evidence subset C, under fixed background knowledge and rules, entails q.
- Individual evidence may be insufficient while a combination is sufficient: F_q({e1}) = 0, F_q({e2}) = 0, but F_q({e1,e2}) = 1.
- Evaluate evidence-set recall, complete-path coverage, retrieval cost, and verification cost, not only single-item hits.
- Query text guides retrieval but is not itself proof evidence. Every retrieved candidate must retain its original memory ID.

## Method A: Basic retrieval (BM25 / optional precomputed vectors)

Goal: establish a reproducible offline lexical retrieval baseline.

Input/output: a target query and memories containing ID/text; output ranked memory IDs and scores.

Steps: tokenize, build an inverted index, compute BM25 scores, and return top-k. The optional cosine adapter accepts precomputed vectors and does not generate embeddings.

Hypothesis: lexical retrieval can recall directly related evidence but may miss paraphrases, hidden multi-hop relations, and joint evidence.

Strengths: simple, interpretable, offline, and dependency-free.

Failure modes: query and evidence use different wording; a key item mentions only one endpoint; several items must be combined; lexical hard negatives rank highly.

Status: BM25 baseline implemented; optional precomputed-vector cosine adapter implemented; performance requires benchmark evaluation.

## Method B: Local graph diffusion

Goal: discover multi-hop evidence by expanding from discovered entities, memories, or relations along verifiable connections.

Input/output: seed nodes and sourced relations; output expanded candidates with paths and hop counts.

Steps: build local adjacency from sourced relations, expand neighbors under a budget, and record provenance and visited states.

Hypothesis: where useful local relations can be extracted, graph expansion can discover multi-hop evidence missed by one-shot retrieval.

Strengths: uses structure beyond lexical overlap.

Failure modes: bad relation extraction, missing edges, branch explosion, and propagation of false links.

Status: not implemented.

## Method C: Spindle-style bidirectional recursive bridging

Goal: recursively search for unknown-length intermediate evidence from both endpoints of a target relation.

Input/output: target endpoints A and B plus relation R; output bridge candidates, paths, and unresolved gaps.

Steps: search associations of A and B separately; propose intermediate nodes only from actual retrieved memories; split A-to-B into A-to-M and M-to-B subproblems and recurse; retain multiple paths under a budget.

Hypothesis: when intermediate relations are locally retrievable, bidirectional recursion can discover long chains more efficiently than one-sided search.

Strengths: explicitly uses both target endpoints and records unresolved gaps.

Failure modes: bridge nodes are not salient, too many candidates, recursive branch explosion, fabricated nodes, or locally plausible edges that do not form a valid full path.

Status: not implemented.

## Method D: Goal-directed backward search / missing premises

Goal: infer possible premises from the target and retrieve actual evidence for those subgoals.

Input/output: target proposition and partial proof state; output subgoals and retrieval results.

Steps: generate missing-premise hypotheses, convert them to retrieval queries, verify retrieved memories, and update incomplete proof states.

Hypothesis: when a target decomposes into retrievable premises, backward search can reduce irrelevant candidates.

Strengths: target constraints guide search direction.

Failure modes: wrong premises, confirmation bias from target leakage, treating hypotheses as facts, and excessive premise space.

Status: not implemented.

## Method E: Exploration–exploitation search

Goal: allocate budget between deepening known high-value regions and exploring uncovered regions.

Input/output: current search state, strategy feedback, and remaining budget; output the next strategy or region.

Steps: track coverage, candidate value, and uncertainty; reserve budget for exploration and exploitation; update choices as delayed results arrive.

Hypothesis: in sparse or delayed-reward settings, maintaining exploration budget reduces the risk of being trapped in a local optimum.

Strengths: avoids permanently discarding evidence that has no immediate single-item payoff.

Failure modes: expensive exploration, biased value estimates, delayed credit assignment, and unstable budget allocation.

Status: not implemented.

## Method F: Joint-evidence search / incomplete proof states

Goal: discover evidence combinations that are individually insufficient but jointly entail the target.

Input/output: candidate memories, target, and executable verification rules; output verified sufficient evidence sets and incomplete proof states.

Steps: represent joint premises with AND/OR structures or hypergraphs; preserve missing conditions; retrieve missing premises; verify full combinations; optionally minimize sufficient sets.

Hypothesis: explicitly preserving incomplete proof states can improve joint-evidence discovery and reduce blind combination enumeration.

Strengths: directly addresses synergistic evidence and alternative recovery paths.

Failure modes: unreliable verifier, exponential combination space, missing background rules, and non-monotonic reasoning that complicates minimization.

Status: not implemented.

## Shared experimental rules

1. Use fixed seeds and auditable ground truth.
2. Retrieval receives only queries and memories, never gold labels.
3. Report evidence recall at k, complete-path hit rate, candidate counts, query counts, index-build time, and query time.
4. Analyze direct, multi-hop, joint-evidence, and multiple-path cases separately.
5. Use the same data and comparable budgets across methods; account for added verification costs.
6. Do not generalize synthetic results directly to real long-term memory systems.
