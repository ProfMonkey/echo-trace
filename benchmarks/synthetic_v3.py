"""V3 strict-access benchmark with misleading but lexically similar memories."""
from __future__ import annotations
import random

SEED = 20261019
DECOYS_PER_PREMISE = 8


def _memory(mid: str, predicate: str, *args: str) -> dict:
    return {"id": mid, "text": f"{predicate}({', '.join(args)})",
            "facts": [{"predicate": predicate, "args": list(args)}]}


def build_benchmark(corpus_size: int = 10_000, scenarios_per_type: int = 5):
    """Build direct, two-hop and three-premise queries with hard distractors.

    For every true premise, eight memories share the same predicate and known
    endpoint but bind a wrong bridge variable. The correct evidence is placed
    after them, so no method can succeed by a free exact-fact lookup.
    """
    rng, memories, queries, truth = random.Random(SEED), [], [], []
    serial = 0

    def add(predicate, *args):
        nonlocal serial
        serial += 1
        mid = f"M{serial:05d}"
        memories.append(_memory(mid, predicate, *args))
        return mid

    for scenario in ("direct", "workstation_path", "project_path", "joint_evidence"):
        for i in range(scenarios_per_type):
            code = scenario[:2].upper()
            p, b, qid = f"P{i:04d}_{code}", f"B{i:04d}_{code}", f"Q{code}{i:03d}"
            if scenario == "direct":
                path = [add("office_location", p, b)]
                relation, question = "office_location", f"Is {p}'s office located in {b}?"
            elif scenario == "workstation_path":
                w = f"W{i:04d}_{code}"
                for d in range(DECOYS_PER_PREMISE): add("uses", p, f"DW{i:04d}_{d}")
                uses = add("uses", p, w)
                for d in range(DECOYS_PER_PREMISE): add("located_in", f"XW{i:04d}_{d}", b)
                located = add("located_in", w, b)
                path, relation, question = [uses, located], "office_location", f"Is {p}'s office located in {b}?"
            elif scenario == "project_path":
                j = f"J{i:04d}_{code}"
                for d in range(DECOYS_PER_PREMISE): add("leads", p, f"DJ{i:04d}_{d}")
                leads = add("leads", p, j)
                for d in range(DECOYS_PER_PREMISE): add("office_in", f"XJ{i:04d}_{d}", b)
                office = add("office_in", j, b)
                path, relation, question = [leads, office], "office_location", f"Is {p}'s office located in {b}?"
            else:
                j, c = f"J{i:04d}_{code}", f"C{i:04d}_{code}"
                for d in range(DECOYS_PER_PREMISE): add("assigned_to", p, f"DJ{i:04d}_{d}")
                assigned = add("assigned_to", p, j)
                for d in range(DECOYS_PER_PREMISE): add("holds_credential", p, f"DC{i:04d}_{d}")
                credential = add("holds_credential", p, c)
                for d in range(DECOYS_PER_PREMISE): add("jointly_authorizes", f"XJ{i:04d}_{d}", f"XC{i:04d}_{d}", b)
                authorized = add("jointly_authorizes", j, c, b)
                path, relation, question = [assigned, credential, authorized], "authorized_access", f"Does {p} have authorized access to {b}?"
            target = {"subject": p, "object": b, "relation": relation}
            queries.append({"id": qid, "text": question, "target": target})
            truth.append({"query_id": qid, "scenario_type": scenario, "target": target,
                          "gold_paths": [path], "gold_evidence_ids": path})

    predicates = ("uses", "located_in", "assigned_to", "holds_credential", "leads", "office_in")
    while len(memories) < corpus_size:
        predicate = rng.choice(predicates)
        add(predicate, f"NOISE{serial:05d}", f"VALUE{rng.randrange(corpus_size):05d}")
    return memories, queries, truth
