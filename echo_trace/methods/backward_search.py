"""D: rule-first backward retrieval with a capped direct lexical probe."""
from __future__ import annotations
from ..budget import SearchBudget
from .common import PreparedCorpus, finalise, guided_search, open_ranked

DIRECT_CANDIDATE_CAP = 5


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    budget = SearchBudget(max_opened_memories=max_opened_memories)
    direct = prepared.retrieve([target["relation"], target["subject"], target["object"]], DIRECT_CANDIDATE_CAP, require_all=True)
    proof = open_ranked(prepared, direct, target, budget)
    if not proof and len(budget.opened_ids) < max_opened_memories:
        proof = guided_search(prepared, target, budget)
    return finalise(prepared, target, budget, proof)
