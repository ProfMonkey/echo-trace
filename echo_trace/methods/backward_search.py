"""Bounded, deterministic goal-directed backward search over memory facts.

The rule engine treats backward-generated premises as hypotheses.  A premise is
only proved after an input memory matches one of the deliberately small fact
patterns in this module.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from echo_trace.bm25 import BM25Index


_MAX_DEPTH = 16
_VARIABLE = re.compile(r"^\?[A-Za-z_][A-Za-z0-9_]*$")
_FACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("uses", re.compile(r"\bPerson\s+(\S+)\s+uses\s+workstation\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("located_in", re.compile(r"\bWorkstation\s+(\S+)\s+is\s+located\s+in\s+building\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("office_location", re.compile(r"\bPerson\s+(\S+)\s+office\s+location\s+is\s+building\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("assigned_to", re.compile(r"\bPerson\s+(\S+)\s+is\s+assigned\s+to\s+project\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("holds", re.compile(r"\bPerson\s+(\S+)\s+holds\s+credential\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("leads", re.compile(r"\bPerson\s+(\S+)\s+leads\s+project\s+(\S+?)[.。](?:\s|$)", re.I)),
    ("project_office", re.compile(r"\bProject\s+(\S+)\s+has\s+its\s+office\s+in\s+building\s+(\S+?)[.。](?:\s|$)", re.I)),
)


def _goal(predicate: Any, args: Sequence[Any]) -> tuple[str, tuple[str, ...]]:
    if not isinstance(predicate, str) or not predicate:
        raise ValueError("predicate must be a non-empty string")
    if not isinstance(args, Sequence) or isinstance(args, (str, bytes)):
        raise ValueError("goal args must be a sequence")
    values = tuple(str(value) for value in args)
    if not values or any(not value for value in values):
        raise ValueError("goal args must be non-empty")
    return predicate, values


def _goal_dict(goal: tuple[str, tuple[str, ...]]) -> dict[str, Any]:
    return {"predicate": goal[0], "args": list(goal[1])}


def _parse_facts(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Extract only documented, English synthetic-corpus fact sentences."""
    found: list[tuple[str, tuple[str, ...]]] = []
    for predicate, pattern in _FACT_PATTERNS:
        for match in pattern.finditer(text):
            found.append((predicate, tuple(match.groups())))
    return found


def _direct_query(goal: tuple[str, tuple[str, ...]]) -> str:
    words = goal[0].replace("_", " ")
    return " ".join((words, *(arg for arg in goal[1] if not _VARIABLE.match(arg))))


def _fact_bindings(
    goal: tuple[str, tuple[str, ...]], fact: tuple[str, tuple[str, ...]]
) -> dict[str, str] | None:
    if goal[0] != fact[0] or len(goal[1]) != len(fact[1]):
        return None
    bindings: dict[str, str] = {}
    for expected, actual in zip(goal[1], fact[1]):
        if _VARIABLE.match(expected):
            previous = bindings.get(expected)
            if previous is not None and previous != actual:
                return None
            bindings[expected] = actual
        elif expected != actual:
            return None
    return bindings


def _match_conclusion(
    conclusion: Mapping[str, Any], goal: tuple[str, tuple[str, ...]]
) -> dict[str, str] | None:
    try:
        predicate, args = _goal(conclusion.get("predicate"), conclusion.get("args", ()))
    except (AttributeError, ValueError):
        return None
    if predicate != goal[0] or len(args) != len(goal[1]):
        return None
    bindings: dict[str, str] = {}
    for expected, actual in zip(args, goal[1]):
        if _VARIABLE.match(expected):
            old = bindings.get(expected)
            if old is not None and old != actual:
                return None
            bindings[expected] = actual
        elif expected != actual:
            return None
    return bindings


def _premises(rule: Mapping[str, Any], bindings: Mapping[str, str]) -> list[tuple[str, tuple[str, ...]]] | None:
    raw_premises = rule.get("premises")
    if not isinstance(raw_premises, Sequence) or isinstance(raw_premises, (str, bytes)) or not raw_premises:
        return None
    output: list[tuple[str, tuple[str, ...]]] = []
    for premise in raw_premises:
        if not isinstance(premise, Mapping):
            return None
        try:
            predicate, raw_args = _goal(premise.get("predicate"), premise.get("args", ()))
        except (AttributeError, ValueError):
            return None
        args: list[str] = []
        for arg in raw_args:
            if _VARIABLE.match(arg):
                # An unbound premise variable is grounded by an earlier
                # verified premise in this same rule application.
                args.append(bindings.get(arg, arg))
            else:
                args.append(arg)
        output.append((predicate, tuple(args)))
    return output


def _infer_target(query: str) -> tuple[str, tuple[str, ...]] | None:
    """Infer only the synthetic office-location target; otherwise decline to guess."""
    if "office location" not in query.lower():
        return None
    person = re.search(r"\bP\d+\b", query)
    building = re.search(r"\bB\d+\b", query)
    if not person or not building:
        return None
    return "office_location", (person.group(0), building.group(0))


def search(
    query: str,
    corpus: Sequence[Mapping[str, str]],
    *,
    budget: int = 100,
    seed: int = 0,
    target: Mapping[str, str] | None = None,
    rules: Sequence[Mapping[str, Any]] | None = None,
    initial_evidence_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Search for a rule-supported proof without treating hypotheses as facts.

    ``seed`` is accepted for the common interface; all ordering is deterministic
    and therefore does not use randomness.  ``initial_evidence_ids`` are only
    retained when they name corpus records; they are not considered verified.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    memories = list(corpus)
    index = BM25Index(memories)
    valid_ids = {str(record["id"]) for record in memories}
    if target is None:
        target_goal = _infer_target(query)
    else:
        if not isinstance(target, Mapping):
            raise TypeError("target must be a mapping")
        target_goal = _goal(target.get("relation"), (target.get("subject"), target.get("object")))

    facts_by_id = {str(record["id"]): _parse_facts(record["text"]) for record in memories}
    cost = {
        "preprocessing_memories_scanned": len(memories), "retrieval_calls": 0,
        "scored_candidates": 0, "expansion_steps": 0, "verification_calls": 0,
        "budget_used": 0, "budget_limit": budget,
    }
    trace: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    unresolved_keys: set[tuple[str, tuple[str, ...], str]] = set()
    retrieved_ids: list[str] = []
    retrieved_set: set[str] = set()
    active: set[tuple[str, tuple[str, ...]]] = set()
    result_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any] | None] = {}

    def remaining() -> int:
        return budget - cost["budget_used"]

    def add_unresolved(goal: tuple[str, tuple[str, ...]], reason: str) -> None:
        key = (goal[0], goal[1], reason)
        if key not in unresolved_keys:
            unresolved_keys.add(key)
            unresolved.append({"subgoal": _goal_dict(goal), "reason": reason})

    for memory_id in initial_evidence_ids:
        if str(memory_id) in valid_ids:
            trace.append({"memory_id": str(memory_id), "reason": "caller-supplied candidate; not automatically verified", "parent_ids": [], "source": "initial_evidence"})

    def retrieve_and_verify(goal: tuple[str, tuple[str, ...]]) -> dict[str, Any] | None:
        if remaining() <= 0:
            add_unresolved(goal, "budget_exhausted_before_retrieval")
            return None
        cost["budget_used"] += 1
        cost["retrieval_calls"] += 1
        candidates, candidate_count = index.search_with_stats(_direct_query(goal), top_k=remaining())
        cost["scored_candidates"] += candidate_count
        for candidate in candidates:
            if remaining() <= 0:
                add_unresolved(goal, "budget_exhausted_during_verification")
                return None
            cost["budget_used"] += 1
            cost["verification_calls"] += 1
            memory_id = candidate.memory_id
            if memory_id not in retrieved_set:
                retrieved_set.add(memory_id)
                retrieved_ids.append(memory_id)
            match_bindings = next(
                (
                    bindings for fact in facts_by_id[memory_id]
                    if (bindings := _fact_bindings(goal, fact)) is not None
                ),
                None,
            )
            matches = match_bindings is not None
            trace.append({
                "memory_id": memory_id,
                "reason": "parsed fact matches requested premise" if matches else "BM25 candidate did not match the requested predicate and arguments",
                "parent_ids": [], "source": "bm25",
            })
            if matches:
                return {
                    "goal": _goal_dict(goal), "rule_id": "direct_fact",
                    "evidence_ids": [memory_id], "bindings": match_bindings,
                }
        return None

    usable_rules = [rule for rule in (rules or ()) if isinstance(rule, Mapping)]

    def prove(goal: tuple[str, tuple[str, ...]], depth: int) -> dict[str, Any] | None:
        if goal in result_cache:
            return result_cache[goal]
        if depth > _MAX_DEPTH:
            add_unresolved(goal, "maximum_depth_reached")
            result_cache[goal] = None
            return None
        if goal in active:
            add_unresolved(goal, "cyclic_rule_path")
            return None
        active.add(goal)
        try:
            direct = retrieve_and_verify(goal)
            if direct is not None:
                result_cache[goal] = direct
                return direct
            if not usable_rules:
                add_unresolved(goal, "no_usable_rules; direct fact retrieval only")
                result_cache[goal] = None
                return None
            matched_rule = False
            for rule in usable_rules:
                conclusion = rule.get("conclusion")
                if not isinstance(conclusion, Mapping):
                    continue
                bindings = _match_conclusion(conclusion, goal)
                if bindings is None:
                    continue
                premises = _premises(rule, bindings)
                if premises is None:
                    continue
                matched_rule = True
                if remaining() <= 0:
                    add_unresolved(goal, "budget_exhausted_before_rule_expansion")
                    break
                cost["budget_used"] += 1
                cost["expansion_steps"] += 1
                rule_id = str(rule.get("id", "unnamed_rule"))
                trace.append({"memory_id": None, "reason": "backward rule generated unverified premise hypotheses", "parent_ids": [], "source": "backward_rule", "rule_id": rule_id, "goal": _goal_dict(goal), "subgoals": [_goal_dict(item) for item in premises]})
                proofs: list[dict[str, Any]] = []
                premise_bindings = dict(bindings)
                for raw_premise in premises:
                    premise = (
                        raw_premise[0],
                        tuple(premise_bindings.get(arg, arg) for arg in raw_premise[1]),
                    )
                    proof = prove(premise, depth + 1)
                    if proof is None:
                        break
                    proofs.append(proof)
                    conflict = False
                    for variable, value in proof.get("bindings", {}).items():
                        previous = premise_bindings.get(variable)
                        if previous is not None and previous != value:
                            conflict = True
                            break
                        premise_bindings[variable] = value
                    if conflict:
                        proofs.pop()
                        break
                if len(proofs) == len(premises):
                    evidence_ids = []
                    for proof in proofs:
                        for memory_id in proof["evidence_ids"]:
                            if memory_id not in evidence_ids:
                                evidence_ids.append(memory_id)
                    complete = {"goal": _goal_dict(goal), "rule_id": rule_id, "evidence_ids": evidence_ids, "premises": proofs, "bindings": premise_bindings}
                    result_cache[goal] = complete
                    return complete
            if not matched_rule:
                add_unresolved(goal, "no_rule_conclusion_matches_subgoal")
            elif not any(item["subgoal"] == _goal_dict(goal) for item in unresolved):
                add_unresolved(goal, "required_premise_not_verified")
            result_cache[goal] = None
            return None
        finally:
            active.remove(goal)

    completed_proofs: list[dict[str, Any]] = []
    if target_goal is None:
        unresolved.append({"subgoal": None, "reason": "target_missing_and_not_deterministically_inferable"})
    else:
        proof = prove(target_goal, 0)
        if proof is not None:
            completed_proofs.append(proof)

    return {
        "method": "goal_directed_backward_search",
        "retrieved_ids": retrieved_ids,
        "cost": cost,
        "trace": trace,
        "completed_proofs": completed_proofs,
        "unresolved": unresolved,
        "seed": seed,
    }
