"""F: target-first compositional search with no global fact visibility."""
from __future__ import annotations
from ..budget import SearchBudget
from .common import PreparedCorpus, finalise, guided_search, open_ranked


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    budget = SearchBudget(max_opened_memories=max_opened_memories)
    proof = open_ranked(prepared, prepared.retrieve([target["relation"], target["subject"], target["object"]], require_all=True), target, budget)
    if not proof and len(budget.opened_ids) < max_opened_memories:
        proof = guided_search(prepared, target, budget)
    return finalise(prepared, target, budget, proof)
