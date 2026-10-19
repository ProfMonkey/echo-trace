# Method C: Spindle-style bidirectional recursive bridging

`echo_trace.methods.spindle.search` implements the Method C evidence-discovery
procedure.  It is offline, deterministic, and uses only the Python standard
library.  It receives a query, a corpus of `{"id", "text"}` memories, and an
explicit target with `subject`, `object`, and `relation`.

## Procedure

1. The corpus is scanned once to extract only a small, documented set of binary
   facts, each retaining its original memory ID.  Supported English templates
   include `Person P uses workstation W`, `Workstation W is located in building
   B`, `Person P leads project J`, `Person P is assigned to project J`, and
   `Project J has its office in building B`.  A constrained `A located_in B`
   form is also accepted for synthetic studies.  This is pattern extraction,
   not general natural-language understanding.
2. BM25 independently searches from the subject and the object; it does not
   start with a joint A-and-B-only query.  Caller-provided IDs are retained only
   if they are actual corpus IDs.
3. Each selected, sourced fact incident to a frontier node proposes its other
   endpoint as a bridge.  The two arms alternate recursive association queries.
   A bridge is recorded when states from the two arms meet.  Multiple paths per
   node are retained (up to three), while node-in-path cycle checks, state
   de-duplication, a depth limit of four edges, and top-eight BM25 fan-out keep
   expansion finite.
4. A bridge path remains a candidate, not a proof.  If monotonic binary Horn
   `rules` are provided, a small forward chainer verifies whether sourced,
   retrieved facts derive the exact target predicate and endpoints.  Only then
   is a result added to `completed_proofs`.

## Budget and costs

`budget` is consumed by every online BM25 call and by the single rule
verification call.  Search stops when it is exhausted.  The result separately
reports corpus scan count, retrieval calls, BM25-scored candidates, expansion
steps, verification calls, and actual budget use.  With `budget=0`, no online
retrieval occurs.  A target is required; the implementation intentionally does
not guess endpoints from free text.

## Example

```python
from echo_trace.methods.spindle import search

result = search(
    "person A office location B",
    [
        {"id": "m1", "text": "Person A uses workstation W."},
        {"id": "m2", "text": "Workstation W is located in building B."},
    ],
    target={"subject": "A", "object": "B", "relation": "office_location"},
    rules=[{
        "id": "office-from-workstation",
        "premises": [
            {"predicate": "uses", "args": ["?p", "?w"]},
            {"predicate": "located_in", "args": ["?w", "?b"]},
        ],
        "conclusion": {"predicate": "office_location", "args": ["?p", "?b"]},
    }],
    budget=12,
)
```

## Limitations

The extractor handles only the stated templates, so paraphrases, negation,
coreference, temporal qualifications, n-ary facts, and Chinese fact patterns
are unresolved rather than inferred.  BM25 and fixed fan-out/depth bounds can
miss a real bridge; retaining several paths reduces but does not eliminate that
risk.  The Horn verifier is monotonic and binary only, and cannot establish a
claim unless the supplied rules and retrieved source facts explicitly support
it.  Candidate paths are therefore intentionally reported as unresolved when
rules are absent or insufficient.
