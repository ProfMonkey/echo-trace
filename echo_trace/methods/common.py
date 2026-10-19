"""Strict V3 corpus access protocol.

Search methods may rank raw-memory text and may parse *only* memories that
they have opened. There is deliberately no corpus-wide fact index here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from ..budget import SearchBudget
from ..fact_parser import Fact, parse_memory
from ..proof_engine import Atom, ProofEngine, _unify

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def _tokens(value: str) -> set[str]:
    return {x.upper() for x in _TOKEN.findall(value)}


@dataclass
class PreparedCorpus:
    """Public raw-text index; facts enter only through ``open``."""
    memories: dict[str, dict]
    text_tokens: dict[str, set[str]]
    opened_facts: dict[str, list[Fact]] = field(default_factory=dict)

    def retrieve(self, terms: list[str], limit: int | None = None, *, require_all: bool = False) -> list[str]:
        wanted = _tokens(" ".join(terms))
        scored = [(-len(wanted & tokens), mid) for mid, tokens in self.text_tokens.items()]
        ranked = [mid for score, mid in sorted(scored)
                  if score < 0 and (not require_all or wanted <= self.text_tokens[mid])]
        return ranked if limit is None else ranked[:limit]

    def open(self, memory_id: str, budget: SearchBudget) -> list[Fact] | None:
        if not budget.open(memory_id):
            return None
        if memory_id not in self.opened_facts:
            self.opened_facts[memory_id] = parse_memory(self.memories[memory_id])
        return self.opened_facts[memory_id]

    def facts_for(self, ids: list[str]) -> list[Fact]:
        return [fact for mid in ids for fact in self.opened_facts.get(mid, [])]


def prepare(memories: list[dict]) -> PreparedCorpus:
    records = {str(m["id"]): m for m in memories}
    return PreparedCorpus(records, {mid: _tokens(str(m.get("text", ""))) for mid, m in records.items()})


def target_atom(target: dict) -> Atom:
    return Atom(target["relation"], (target["subject"], target["object"]))


def proof_if_available(prepared: PreparedCorpus, target: dict, budget: SearchBudget) -> list[str] | None:
    """The sole proof entry point; it receives only opened-memory facts."""
    if not budget.verify():
        return None
    return ProofEngine().prove(target_atom(target), prepared.facts_for(budget.opened_ids))


def finalise(prepared: PreparedCorpus, target: dict, budget: SearchBudget, proof: list[str] | None = None) -> dict:
    if proof is None:
        proof = proof_if_available(prepared, target, budget)
    return {"retrieved_ids": list(budget.opened_ids), "completed_proofs": [proof] if proof else [],
            "cost": {"opened_memories": len(budget.opened_ids), "expansion_steps": budget.expansions,
                     "verification_calls": budget.verifications}}


def open_ranked(prepared: PreparedCorpus, ids: list[str], target: dict, budget: SearchBudget) -> list[str] | None:
    for mid in ids:
        if prepared.open(mid, budget) is None:
            break
        proof = proof_if_available(prepared, target, budget)
        if proof:
            return proof
    return None


def query_for_atom(atom: Atom, env: dict[str, str]) -> list[str]:
    """Turn a symbolic subgoal into a raw-text query, omitting unknowns."""
    return [atom.predicate] + [env[x] if x.startswith("?") and x in env else x
                               for x in atom.args if not x.startswith("?") or x in env]


def guided_search(prepared: PreparedCorpus, target: dict, budget: SearchBudget) -> list[str] | None:
    """Rule-guided retrieval without a global fact oracle."""
    engine = ProofEngine()
    query_cache: dict[tuple[str, ...], list[Fact]] = {}
    for rule, base_env in engine.relevant_rules(target_atom(target)):
        states: list[dict[str, str]] = [base_env]
        for premise in rule.premises:
            if not budget.expand():
                return None
            next_states: list[dict[str, str]] = []
            for env in states:
                query = tuple(query_for_atom(premise, env))
                if query not in query_cache:
                    matched_facts: list[Fact] = []
                    for mid in prepared.retrieve(list(query), require_all=True):
                        opened = prepared.open(mid, budget)
                        if opened is None:
                            return proof_if_available(prepared, target, budget)
                        matched_facts.extend(f for f in opened if f.predicate == premise.predicate)
                        proof = proof_if_available(prepared, target, budget)
                        if proof:
                            return proof
                    query_cache[query] = matched_facts
                for fact in query_cache[query]:
                    extended = _unify(premise.args, fact.args, env)
                    if extended is not None:
                        next_states.append(extended)
            states = next_states
            if not states:
                break
    return proof_if_available(prepared, target, budget)


def bridge_search(prepared: PreparedCorpus, target: dict, budget: SearchBudget) -> list[str] | None:
    """Bidirectional variant: grow from the first and final rule premise.

    Unlike ``guided_search``, this does not wait for a forward bridge variable
    before probing the target-side premise. It is therefore a genuine C-style
    two-front search, with a different efficiency/robustness trade-off.
    """
    engine = ProofEngine()
    for rule, env in engine.relevant_rules(target_atom(target)):
        fronts = [rule.premises[0]] if len(rule.premises) == 1 else [rule.premises[0], rule.premises[-1]]
        rankings = []
        for premise in fronts:
            if not budget.expand():
                return None
            rankings.append(iter(prepared.retrieve(query_for_atom(premise, env), require_all=True)))
        active = True
        while active and len(budget.opened_ids) < budget.max_opened_memories:
            active = False
            for ranking in rankings:
                try:
                    mid = next(ranking)
                except StopIteration:
                    continue
                active = True
                if prepared.open(mid, budget) is None:
                    return proof_if_available(prepared, target, budget)
                proof = proof_if_available(prepared, target, budget)
                if proof:
                    return proof
    return proof_if_available(prepared, target, budget)
