"""Bounded compositional evidence search with explicit Horn-rule proofs.

The text extractor deliberately recognises only the small, documented English
patterns used by the synthetic benchmark.  It is not a general natural-language
relation extractor.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence


_PATTERNS: tuple[tuple[re.Pattern[str], str, tuple[int, ...]], ...] = (
    (re.compile(r"Person (\S+) uses workstation (\S+)\.", re.I), "uses", (1, 2)),
    (re.compile(r"Workstation (\S+) is located in building (\S+)\.", re.I), "located_in", (1, 2)),
    (re.compile(r"Person (\S+) is assigned to project (\S+)\.", re.I), "assigned_to", (1, 2)),
    (re.compile(r"Person (\S+) holds credential (\S+)\.", re.I), "holds_credential", (1, 2)),
    (re.compile(r"Project (\S+) and credential (\S+) jointly authorize access to building (\S+)\.", re.I), "jointly_authorizes", (1, 2, 3)),
    (re.compile(r"Person (\S+) leads project (\S+)\.", re.I), "leads", (1, 2)),
    (re.compile(r"Project (\S+) has its office in building (\S+)\.", re.I), "office_in", (1, 2)),
    (re.compile(r"Person (\S+) office location is building (\S+)\.", re.I), "office_location", (1, 2)),
)


@dataclass(frozen=True)
class _Fact:
    predicate: str
    args: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    @property
    def key(self) -> tuple[str, tuple[str, ...]]:
        return self.predicate, self.args


def _extract_facts(corpus: Sequence[Mapping[str, str]]) -> tuple[list[_Fact], dict[str, str]]:
    texts: dict[str, str] = {}
    facts: list[_Fact] = []
    seen: set[str] = set()
    for memory in corpus:
        if "id" not in memory or "text" not in memory:
            raise ValueError("each memory must contain 'id' and 'text'")
        memory_id, text = str(memory["id"]), memory["text"]
        if not memory_id:
            raise ValueError("memory id must not be empty")
        if memory_id in texts:
            raise ValueError(f"duplicate memory id: {memory_id}")
        if not isinstance(text, str):
            raise TypeError(f"text for memory {memory_id!r} must be a string")
        texts[memory_id] = text
        for pattern, predicate, groups in _PATTERNS:
            match = pattern.search(text)
            if match:
                fact = _Fact(predicate, tuple(match.group(i) for i in groups), (memory_id,))
                if (fact.predicate, fact.args, fact.evidence_ids) not in seen:
                    seen.add((fact.predicate, fact.args, fact.evidence_ids))
                    facts.append(fact)
                break
    return facts, texts


def _is_variable(value: str) -> bool:
    return value.startswith("?")


def _unify(template: Sequence[str], values: Sequence[str], bindings: dict[str, str]) -> dict[str, str] | None:
    if len(template) != len(values):
        return None
    result = dict(bindings)
    for left, right in zip(template, values):
        if _is_variable(left):
            if left in result and result[left] != right:
                return None
            result[left] = right
        elif left != right:
            return None
    return result


def _ground(parts: Sequence[str], bindings: Mapping[str, str]) -> tuple[str, ...] | None:
    answer: list[str] = []
    for part in parts:
        if _is_variable(part):
            if part not in bindings:
                return None
            answer.append(bindings[part])
        else:
            answer.append(part)
    return tuple(answer)


def _normalise_rules(rules: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    normalised: list[dict[str, Any]] = []
    for index, raw in enumerate(rules or ()):
        try:
            rule_id = str(raw.get("id", f"rule_{index}"))
            premises = raw["premises"]
            conclusion = raw["conclusion"]
            conclusion_predicate = str(conclusion["predicate"])
            conclusion_args = tuple(str(item) for item in conclusion["args"])
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f"invalid rule at index {index}") from error
        if not rule_id or not isinstance(premises, Sequence) or isinstance(premises, (str, bytes)):
            raise ValueError(f"invalid rule at index {index}")
        parsed_premises: list[tuple[str, tuple[str, ...]]] = []
        for premise in premises:
            try:
                parsed_premises.append((str(premise["predicate"]), tuple(str(a) for a in premise["args"])))
            except (AttributeError, KeyError, TypeError) as error:
                raise ValueError(f"invalid premise in rule {rule_id!r}") from error
        # A zero-premise rule would manufacture a result without source evidence.
        if parsed_premises:
            normalised.append({"id": rule_id, "premises": tuple(parsed_premises), "conclusion": (conclusion_predicate, conclusion_args)})
    return normalised


def _add_fact(store: dict[tuple[str, tuple[str, ...]], list[_Fact]], fact: _Fact) -> bool:
    choices = store[fact.key]
    if any(item.evidence_ids == fact.evidence_ids for item in choices):
        return False
    choices.append(fact)
    choices.sort(key=lambda item: (len(item.evidence_ids), item.evidence_ids))
    # Preserve alternatives but bound proof variants to prevent exponential growth.
    del choices[8:]
    return fact in choices


def _rule_combinations(rule: Mapping[str, Any], store: Mapping[tuple[str, tuple[str, ...]], list[_Fact]]) -> list[tuple[dict[str, str], tuple[_Fact, ...]]]:
    by_predicate: dict[str, list[_Fact]] = defaultdict(list)
    for facts in store.values():
        for fact in facts:
            by_predicate[fact.predicate].append(fact)
    states: list[tuple[dict[str, str], tuple[_Fact, ...]]] = [({}, ())]
    for predicate, args in rule["premises"]:
        next_states: list[tuple[dict[str, str], tuple[_Fact, ...]]] = []
        for bindings, selected in states:
            for fact in by_predicate.get(predicate, ()):
                updated = _unify(args, fact.args, bindings)
                if updated is not None:
                    next_states.append((updated, selected + (fact,)))
        states = next_states
        if not states:
            break
    return states


def _partial_states(target_key: tuple[str, tuple[str, ...]], rules: Sequence[Mapping[str, Any]], store: Mapping[tuple[str, tuple[str, ...]], list[_Fact]]) -> list[dict[str, Any]]:
    """Build backward-facing AND states for the requested target.

    These are diagnostic search states.  They are deliberately kept even when
    no complete rule grounding is currently available.
    """
    target_predicate, target_args = target_key
    by_predicate: dict[str, list[_Fact]] = defaultdict(list)
    for facts in store.values():
        for fact in facts:
            by_predicate[fact.predicate].append(fact)
    output: list[dict[str, Any]] = []
    for rule in rules:
        conclusion_predicate, conclusion_args = rule["conclusion"]
        if conclusion_predicate != target_predicate:
            continue
        root = _unify(conclusion_args, target_args, {})
        if root is None:
            continue
        frontier: list[tuple[dict[str, str], list[str], list[dict[str, Any]], list[dict[str, Any]]]] = [(root, [], [], [])]
        for predicate, args in rule["premises"]:
            next_frontier = []
            for bindings, evidence_ids, satisfied, missing in frontier:
                matched = False
                for fact in by_predicate.get(predicate, ()):
                    updated = _unify(args, fact.args, bindings)
                    if updated is not None:
                        matched = True
                        next_frontier.append((updated, evidence_ids + list(fact.evidence_ids), satisfied + [{"predicate": predicate, "args": list(fact.args), "evidence_ids": list(fact.evidence_ids)}], missing))
                if not matched:
                    grounded = _ground(args, bindings)
                    next_frontier.append((bindings, evidence_ids, satisfied, missing + [{"predicate": predicate, "args": list(grounded) if grounded else list(args)}]))
            frontier = next_frontier[:64]
        for bindings, evidence_ids, satisfied, missing in frontier:
            if missing:
                output.append({"target": {"predicate": target_predicate, "args": list(target_args)}, "rule_id": rule["id"], "satisfied": satisfied, "missing": missing, "evidence_ids": sorted(set(evidence_ids)), "status": "incomplete"})
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for state in output:
        key = (state["rule_id"], tuple(state["evidence_ids"]), tuple((item["predicate"], tuple(item["args"])) for item in state["missing"]))
        unique[key] = state
    return list(unique.values())[:64]


def _proves_with_evidence(target_key: tuple[str, tuple[str, ...]], facts: Sequence[_Fact], rules: Sequence[Mapping[str, Any]], evidence_ids: set[str]) -> bool:
    """Re-verify a candidate set without using its previously derived facts."""
    store: dict[tuple[str, tuple[str, ...]], list[_Fact]] = defaultdict(list)
    for fact in facts:
        if set(fact.evidence_ids).issubset(evidence_ids):
            _add_fact(store, fact)
    changed = True
    while changed:
        changed = False
        for rule in rules:
            for bindings, chosen in _rule_combinations(rule, store):
                predicate, template = rule["conclusion"]
                args = _ground(template, bindings)
                if args is None:
                    continue
                evidence = tuple(sorted({item for fact in chosen for item in fact.evidence_ids}))
                if _add_fact(store, _Fact(predicate, args, evidence)):
                    changed = True
    return bool(store.get(target_key))


def search(query: str, corpus: Sequence[Mapping[str, str]], *, budget: int = 100, seed: int = 0, target: Mapping[str, str] | None = None, rules: Sequence[Mapping[str, Any]] | None = None, initial_evidence_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Search for evidence combinations proving an explicitly supplied target.

    ``seed`` is accepted for the shared interface; the algorithm is deterministic
    and does not use random sampling.  A missing target is unresolved rather than
    guessed from prose.
    """
    del seed
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    facts, texts = _extract_facts(corpus)
    unknown_initial = sorted(set(str(item) for item in initial_evidence_ids) - set(texts))
    rule_list = _normalise_rules(rules)
    cost = {"preprocessing_memories_scanned": len(corpus), "retrieval_calls": 0, "scored_candidates": len(facts), "expansion_steps": 0, "verification_calls": 0, "budget_used": 0, "budget_limit": budget}
    trace = [{"memory_id": fact.evidence_ids[0], "reason": f"matched supported pattern for {fact.predicate}", "parent_ids": [], "source": "fact_extraction"} for fact in facts]
    base: dict[tuple[str, tuple[str, ...]], list[_Fact]] = defaultdict(list)
    for fact in facts:
        _add_fact(base, fact)
    if target is None or not {"subject", "object", "relation"}.issubset(target):
        return {"method": "compositional_evidence_search", "retrieved_ids": [], "cost": cost, "trace": trace, "completed_proofs": [], "unresolved": [{"reason": "target is required; query text is not guessed as proof target"}], "stopped_reason": "target_missing"}
    target_key = (str(target["relation"]), (str(target["subject"]), str(target["object"])))
    stopped_reason: str | None = None
    # Forward chaining over actual facts.  Each successful grounded rule attempt
    # consumes online budget, so unbounded combination enumeration is impossible.
    changed = True
    while changed and cost["budget_used"] < budget:
        changed = False
        for rule in rule_list:
            for bindings, chosen in _rule_combinations(rule, base):
                conclusion_predicate, conclusion_template = rule["conclusion"]
                conclusion_args = _ground(conclusion_template, bindings)
                if conclusion_args is None:
                    continue
                evidence = tuple(sorted({memory_id for fact in chosen for memory_id in fact.evidence_ids}))
                candidate = _Fact(conclusion_predicate, conclusion_args, evidence)
                if candidate.evidence_ids in [item.evidence_ids for item in base.get(candidate.key, [])]:
                    continue
                if cost["budget_used"] >= budget:
                    break
                cost["budget_used"] += 1
                cost["expansion_steps"] += 1
                if _add_fact(base, candidate):
                    changed = True
                    trace.append({"memory_id": evidence[0] if evidence else "", "reason": f"rule {rule['id']} derived {conclusion_predicate}", "parent_ids": list(evidence), "source": "forward_rule"})
            if cost["budget_used"] >= budget:
                break
        if cost["budget_used"] >= budget and changed:
            stopped_reason = "budget_exhausted"
    target_facts = list(base.get(target_key, ()))
    completed: list[dict[str, Any]] = []
    for fact in target_facts:
        if cost["budget_used"] >= budget:
            stopped_reason = "budget_exhausted"
            break
        cost["budget_used"] += 1
        cost["verification_calls"] += 1
        minimal_ids = list(fact.evidence_ids)
        removed: list[str] = []
        for memory_id in list(minimal_ids):
            if cost["budget_used"] >= budget:
                stopped_reason = "budget_exhausted"
                break
            cost["budget_used"] += 1
            cost["verification_calls"] += 1
            trial = set(minimal_ids)
            trial.remove(memory_id)
            if _proves_with_evidence(target_key, facts, rule_list, trial):
                minimal_ids.remove(memory_id)
                removed.append(memory_id)
        completed.append({"target": {"predicate": target_key[0], "args": list(target_key[1])}, "evidence_ids": minimal_ids, "verified": True, "minimal": not stopped_reason, "removed_redundant_evidence_ids": removed})
    # Distinct minimal candidates only; forward chaining stores the shortest variants first.
    distinct: dict[tuple[str, ...], dict[str, Any]] = {tuple(item["evidence_ids"]): item for item in completed}
    completed = [distinct[key] for key in sorted(distinct, key=lambda ids: (len(ids), ids))]
    unresolved = _partial_states(target_key, rule_list, base) if not completed else []
    if unknown_initial:
        unresolved.append({"reason": "unknown initial evidence ids", "evidence_ids": unknown_initial})
    retrieved = []
    for item in completed:
        retrieved.extend(item["evidence_ids"])
    for state in unresolved:
        retrieved.extend(state.get("evidence_ids", []))
    retrieved = list(dict.fromkeys(item for item in retrieved if item in texts))
    return {"method": "compositional_evidence_search", "retrieved_ids": retrieved, "cost": cost, "trace": trace, "completed_proofs": completed, "unresolved": unresolved, "stopped_reason": stopped_reason}
