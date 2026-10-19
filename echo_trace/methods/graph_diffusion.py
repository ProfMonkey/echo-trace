"""B: incremental graph diffusion; edges appear only after opening."""
from __future__ import annotations
from ..budget import SearchBudget
from .common import PreparedCorpus, finalise, proof_if_available


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    budget = SearchBudget(max_opened_memories=max_opened_memories)
    queue, seen = [target["subject"], target["object"]], set()
    while queue and len(budget.opened_ids) < max_opened_memories:
        entity = queue.pop(0)
        if entity in seen or not budget.expand():
            continue
        seen.add(entity)
        for mid in prepared.retrieve([entity]):
            opened = prepared.open(mid, budget)
            if opened is None:
                break
            for fact in opened:
                queue.extend(x for x in fact.args if x not in seen)
            proof = proof_if_available(prepared, target, budget)
            if proof:
                return finalise(prepared, target, budget, proof)
    return finalise(prepared, target, budget)
