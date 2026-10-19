"""V3.1 one-variable-at-a-time failure-boundary benchmark."""
from __future__ import annotations
import random

SEED = 20261020

ALIASES = {
    "uses": "operates", "located_in": "situated_at", "office_location": "office_at",
    "leads": "manages", "office_in": "based_at", "assigned_to": "works_on",
    "holds_credential": "carries_badge", "jointly_authorizes": "grants_entry",
}


def _text(predicate: str, args: tuple[str, ...], expression: str) -> str:
    if expression == "canonical":
        return f"{predicate}({', '.join(args)})"
    label = ALIASES.get(predicate, predicate)
    if expression == "alias":
        return f"{label}({', '.join(args)})"
    return f"Record: {' '.join(args)}; relation described as {label.replace('_', ' ')}."


def build_benchmark(*, variable: str, level, corpus_size: int = 10_000,
                    scenarios_per_type: int = 5, seed: int = SEED):
    """Create exactly one manipulated factor while holding all others fixed."""
    rng, memories, queries, truth = random.Random(seed), [], [], []
    serial = 0
    expression = level if variable == "expression" else "canonical"
    is_missing = variable == "missing_evidence" and level == "present"
    has_pseudo_path = variable == "pseudo_complete_path" and level == "present"

    def add(predicate: str, *args: str):
        nonlocal serial
        serial += 1
        mid = f"M{serial:05d}"
        memories.append({"id": mid, "text": _text(predicate, args, expression),
                         "facts": [{"predicate": predicate, "args": list(args)}]})
        return mid

    def decoys_for(p: str, b: str, prefix: str, count: int):
        ids = []
        for d in range(count):
            ids.append(add("uses", p, f"{prefix}U{d}"))
            ids.append(add("located_in", f"{prefix}L{d}", b))
        return ids

    for scenario in ("direct", "workstation_path", "project_path", "joint_evidence"):
        for i in range(scenarios_per_type):
            code, p, b = scenario[:2].upper(), f"P{i:03d}_{scenario[:2].upper()}", f"B{i:03d}_{scenario[:2].upper()}"
            qid, path, valid = f"Q{code}{i:03d}", [], True
            if scenario == "direct":
                if is_missing:
                    valid = False
                else:
                    path = [add("office_location", p, b)]
                relation = "office_location"
            elif scenario == "workstation_path":
                w = f"W{i:03d}_{code}"
                if variable == "interference": decoys_for(p, b, f"I{i}_", int(level))
                if variable == "bridge_ambiguity":
                    for d in range(int(level) - 1):
                        wrong = f"AW{i:03d}_{d}"; add("uses", p, wrong); add("located_in", wrong, f"OTHER{i:03d}_{d}")
                if has_pseudo_path:
                    wrong = f"PW{i:03d}"; add("uses", p, wrong); add("located_in", wrong, f"NOT_{b}"); add("located_in", f"UNLINKED{i:03d}", b)
                path.append(add("uses", p, w))
                if is_missing: valid = False
                else: path.append(add("located_in", w, b))
                relation = "office_location"
            elif scenario == "project_path":
                j = f"J{i:03d}_{code}"
                if variable == "interference":
                    for d in range(int(level)): add("leads", p, f"IJ{i:03d}_{d}"); add("office_in", f"IX{i:03d}_{d}", b)
                if variable == "bridge_ambiguity":
                    for d in range(int(level) - 1):
                        wrong = f"AJ{i:03d}_{d}"; add("leads", p, wrong); add("office_in", wrong, f"OTHER{i:03d}_{d}")
                if has_pseudo_path:
                    wrong = f"PJ{i:03d}"; add("leads", p, wrong); add("office_in", wrong, f"NOT_{b}"); add("office_in", f"UNLINKED{i:03d}", b)
                path.append(add("leads", p, j))
                if is_missing: valid = False
                else: path.append(add("office_in", j, b))
                relation = "office_location"
            else:
                j, c = f"J{i:03d}_{code}", f"C{i:03d}_{code}"
                if variable == "interference":
                    for d in range(int(level)):
                        add("assigned_to", p, f"IJ{i:03d}_{d}"); add("holds_credential", p, f"IC{i:03d}_{d}"); add("jointly_authorizes", f"IXJ{i:03d}_{d}", f"IXC{i:03d}_{d}", b)
                if variable == "bridge_ambiguity":
                    for d in range(int(level) - 1):
                        wrong = f"AJ{i:03d}_{d}"; add("assigned_to", p, wrong); add("jointly_authorizes", wrong, f"AC{i:03d}_{d}", f"OTHER{i:03d}_{d}")
                if has_pseudo_path:
                    add("assigned_to", p, f"PJ{i:03d}"); add("holds_credential", p, f"PC{i:03d}"); add("jointly_authorizes", f"PJ{i:03d}", f"PC{i:03d}", f"NOT_{b}")
                path.extend([add("assigned_to", p, j), add("holds_credential", p, c)])
                if is_missing: valid = False
                else: path.append(add("jointly_authorizes", j, c, b))
                relation = "authorized_access"

            # Only this variable creates independent alternate proofs.
            paths = [path] if valid else []
            if variable == "multiple_paths" and valid and scenario != "direct":
                for alt in range(int(level) - 1):
                    if scenario == "workstation_path":
                        w2 = f"ALTW{i:03d}_{alt}"; paths.append([add("uses", p, w2), add("located_in", w2, b)])
                    elif scenario == "project_path":
                        j2 = f"ALTJ{i:03d}_{alt}"; paths.append([add("leads", p, j2), add("office_in", j2, b)])
                    else:
                        j2, c2 = f"ALTJ{i:03d}_{alt}", f"ALTC{i:03d}_{alt}"
                        paths.append([add("assigned_to", p, j2), add("holds_credential", p, c2), add("jointly_authorizes", j2, c2, b)])
            target = {"subject": p, "object": b, "relation": relation}
            queries.append({"id": qid, "text": f"Does {p} satisfy {relation} with {b}?", "target": target})
            gold_ids = sorted({mid for item in paths for mid in item})
            truth.append({"query_id": qid, "scenario_type": scenario, "target": target,
                          "has_valid_proof": valid, "gold_paths": paths, "gold_evidence_ids": gold_ids})
    while len(memories) < corpus_size:
        predicate = rng.choice(("uses", "located_in", "assigned_to", "holds_credential", "leads", "office_in"))
        add(predicate, f"NOISE{serial:05d}", f"VALUE{rng.randrange(corpus_size):05d}")
    return memories, queries, truth
