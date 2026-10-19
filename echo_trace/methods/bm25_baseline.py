"""A: lexical baseline under the V3 strict-access protocol."""
from __future__ import annotations
from ..budget import SearchBudget
from .common import PreparedCorpus, finalise, open_ranked


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    budget = SearchBudget(max_opened_memories=max_opened_memories)
    proof = open_ranked(prepared, prepared.retrieve([target["relation"], target["subject"], target["object"]]), target, budget)
    return finalise(prepared, target, budget, proof)
