# Method B: local graph diffusion

`echo_trace.methods.graph_diffusion.search` discovers local, sourced relation
paths.  It is an offline, standard-library-only implementation and does not
read benchmark truth data, call a network service, or use an embedding model.

## Algorithm

1. Scan the supplied corpus once and extract only the explicitly supported
   relation templates below.  Every extracted edge keeps its memory ID and the
   matched text fragment.
2. Use `BM25Index` once as a seed source (when budget permits), combine its
   returned evidence with valid caller-supplied seed IDs, and add explicit
   target endpoints as graph seed nodes.
3. Expand queued adjacent edges in deterministic priority order: an edge
   touching a target endpoint first, then shorter discovered depth, memory ID,
   and parser order.  An edge is inspected at most once and newly discovered
   nodes queue their adjacent edges.
4. Return only original corpus IDs and an auditable trace.  A completed proof
   is emitted only for an explicit direct target fact or a caller-supplied Horn
   rule whose premises are all extracted from retrieved evidence.

The currently supported English patterns are:

- `Person P... uses workstation W...` → `uses(P, W)`
- `Workstation W... is located in building B...` → `located_in(W, B)`
- `Person P... leads project J...` → `leads(P, J)`
- `Project J... has its office in building B...` → `project_office(J, B)`
- `Person P... is assigned to project J...` → `assigned_to(P, J)`
- `Person P... holds credential C...` → `holds(P, C)`
- `Project J... and credential C... jointly authorize access to building B...`
  → `jointly_authorizes(J, C, B)`
- `Person P... office location is building B...` → `office_location(P, B)`

These are intentionally narrow regular expressions.  Chinese copies are not
currently parsed, and arbitrary prose, entity co-occurrence, negation, and
semantic paraphrase are not treated as relations.  In particular, maintenance
tickets that mention a person and building create no positive edge.

## Budget and cost

`budget` limits online search work: one BM25 query costs one unit, each
inspected graph edge costs one unit, and target verification costs one unit.
At zero budget, graph construction is reported as preprocessing but no BM25
query, expansion, or verification is performed.  The result separately records
the corpus scan count, BM25 call count, number of BM25-scored candidates,
expansion steps, verification calls, and used/limit budget.

## Example

```python
from echo_trace.methods.graph_diffusion import search

rules = [{
    "id": "workstation_location",
    "premises": [
        {"predicate": "uses", "args": ["?person", "?workstation"]},
        {"predicate": "located_in", "args": ["?workstation", "?building"]},
    ],
    "conclusion": {
        "predicate": "office_location", "args": ["?person", "?building"]
    },
}]
result = search(
    "P0001 B0001 office location", corpus, budget=20,
    target={"subject": "P0001", "object": "B0001", "relation": "office_location"},
    rules=rules,
)
```

## Limitations

The parser is tailored to the documented synthetic formats and misses valid
paraphrases or unsupported Chinese wording.  It keeps one deterministic
expansion order rather than estimating semantic relevance.  Horn verification
only considers directly retrieved, parsed facts and supplied one-step rules;
it does not perform general multi-rule theorem proving.  A graph path without
an explicit direct relation or valid rule remains unresolved rather than being
claimed as proof.
