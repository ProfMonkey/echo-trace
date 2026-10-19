"""One entailment engine and one rule set for every V2 method."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .fact_parser import Fact


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class Rule:
    name: str
    premises: tuple[Atom, ...]
    conclusion: Atom


def atom(predicate: str, *args: str) -> Atom:
    return Atom(predicate, tuple(args))


RULES: tuple[Rule, ...] = (
    Rule("workstation_to_office", (atom("uses", "?p", "?w"), atom("located_in", "?w", "?b")), atom("office_location", "?p", "?b")),
    Rule("project_to_office", (atom("leads", "?p", "?j"), atom("office_in", "?j", "?b")), atom("office_location", "?p", "?b")),
    Rule("authorization", (atom("assigned_to", "?p", "?j"), atom("holds_credential", "?p", "?c"), atom("jointly_authorizes", "?j", "?c", "?b")), atom("authorized_access", "?p", "?b")),
)


def _unify(pattern: tuple[str, ...], values: tuple[str, ...], env: dict[str, str]) -> dict[str, str] | None:
    if len(pattern) != len(values):
        return None
    result = dict(env)
    for p, value in zip(pattern, values):
        if p.startswith("?"):
            if p in result and result[p] != value:
                return None
            result[p] = value
        elif p != value:
            return None
    return result


def _instantiate(values: tuple[str, ...], env: dict[str, str]) -> tuple[str, ...] | None:
    result = tuple(env.get(v, v) for v in values)
    return None if any(v.startswith("?") for v in result) else result


class ProofEngine:
    def __init__(self, rules: Iterable[Rule] = RULES):
        self.rules = tuple(rules)

    def relevant_rules(self, target: Atom) -> list[tuple[Rule, dict[str, str]]]:
        result = []
        for rule in self.rules:
            if rule.conclusion.predicate != target.predicate:
                continue
            env = _unify(rule.conclusion.args, target.args, {})
            if env is not None:
                result.append((rule, env))
        return result

    def prove(self, target: Atom, facts: Iterable[Fact]) -> list[str] | None:
        """Return one minimal evidence-id proof, supporting any arity."""
        facts = list(facts)
        direct = [f.evidence_id for f in facts if f.predicate == target.predicate and f.args == target.args]
        if direct:
            return [min(direct)]
        for rule, base_env in self.relevant_rules(target):
            states: list[tuple[dict[str, str], list[str]]] = [(base_env, [])]
            for premise in rule.premises:
                next_states = []
                for env, ids in states:
                    for f in facts:
                        if f.predicate != premise.predicate:
                            continue
                        extended = _unify(premise.args, f.args, env)
                        if extended is not None:
                            next_states.append((extended, ids + [f.evidence_id]))
                states = next_states
                if not states:
                    break
            if states:
                ids = min(states, key=lambda x: (len(set(x[1])), x[1]))[1]
                return list(dict.fromkeys(ids))
        return None
