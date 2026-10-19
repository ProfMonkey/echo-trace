"""Spindle-style bidirectional recursive bridging over sourced text facts.

This intentionally small implementation is an evidence-discovery procedure, not
a general natural-language reasoner.  It uses BM25 independently from both
target endpoints, then alternates bounded association searches from the two
frontiers.  Every node and edge it follows comes from a parsed input memory.
"""
from __future__ import annotations

from collections import defaultdict, deque
import re
from typing import Any, Mapping, Sequence

from echo_trace.bm25 import BM25Index


_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bPerson\s+(\S+)\s+uses\s+workstation\s+(\S+)", re.I), "uses"),
    (re.compile(r"\bWorkstation\s+(\S+)\s+is\s+located\s+in\s+building\s+(\S+)", re.I), "located_in"),
    (re.compile(r"\bPerson\s+(\S+)\s+leads\s+project\s+(\S+)", re.I), "leads"),
    (re.compile(r"\bProject\s+(\S+)\s+has\s+its\s+office\s+in\s+building\s+(\S+)", re.I), "located_in"),
    (re.compile(r"\bPerson\s+(\S+)\s+is\s+assigned\s+to\s+project\s+(\S+)", re.I), "assigned_to"),
    # A deliberately constrained, machine-readable fallback for small studies.
    (re.compile(r"(?:^|[.;]\s*)([A-Za-z][\w:-]*)\s+(uses|located_in|leads|assigned_to|links|connected_to)\s+([A-Za-z][\w:-]*)\b", re.I), ""),
)


def _facts(record: Mapping[str, str]) -> list[tuple[str, str, str, str]]:
    """Extract supported binary facts as ``(subject, predicate, object, id)``."""
    memory_id, text = str(record["id"]), record["text"]
    extracted: list[tuple[str, str, str, str]] = []
    for pattern, fixed_predicate in _PATTERNS:
        for match in pattern.finditer(text):
            subject, raw_predicate, obj = (
                (match.group(1), fixed_predicate, match.group(2))
                if fixed_predicate
                else (match.group(1), match.group(2).lower(), match.group(3))
            )
            fact = (subject.rstrip(".,;"), raw_predicate, obj.rstrip(".,;"), memory_id)
            if fact not in extracted:
                extracted.append(fact)
    return extracted


def _empty_result(budget: int, reason: str) -> dict[str, Any]:
    return {
        "method": "spindle_recursive_bridging",
        "retrieved_ids": [],
        "cost": {
            "preprocessing_memories_scanned": 0,
            "retrieval_calls": 0,
            "scored_candidates": 0,
            "expansion_steps": 0,
            "verification_calls": 0,
            "budget_used": 0,
            "budget_limit": budget,
        },
        "trace": [],
        "completed_proofs": [],
        "unresolved": [{"reason": reason}],
    }


def _term(value: str, bindings: Mapping[str, str]) -> str | None:
    if value.startswith("?"):
        return bindings.get(value)
    return value


def _verified_proofs(
    target: Mapping[str, str],
    rules: Sequence[Mapping[str, Any]],
    selected_facts: Sequence[tuple[str, str, str, str]],
) -> list[dict[str, Any]]:
    """Forward-chain simple binary Horn rules, retaining real memory provenance."""
    known: dict[tuple[str, tuple[str, str]], set[str]] = defaultdict(set)
    derivation: dict[tuple[str, tuple[str, str]], list[str]] = {}
    for subject, predicate, obj, memory_id in selected_facts:
        key = (predicate, (subject, obj))
        known[key].add(memory_id)
        derivation.setdefault(key, [])

    # A direct fact is valid evidence for the requested relation too.
    wanted = (str(target["relation"]), (str(target["subject"]), str(target["object"])))
    proofs: list[dict[str, Any]] = []
    if wanted in known:
        proofs.append({"kind": "direct_fact", "evidence_ids": sorted(known[wanted]), "rule_ids": []})

    for _ in range(64):
        changed = False
        for rule in rules:
            premises = rule.get("premises", [])
            conclusion = rule.get("conclusion", {})
            if not isinstance(premises, list) or not isinstance(conclusion, Mapping):
                continue
            states: list[tuple[dict[str, str], set[str], list[str]]] = [({}, set(), [])]
            for premise in premises:
                if not isinstance(premise, Mapping) or len(premise.get("args", [])) != 2:
                    states = []
                    break
                predicate = str(premise.get("predicate", ""))
                left, right = map(str, premise["args"])
                next_states: list[tuple[dict[str, str], set[str], list[str]]] = []
                for bindings, evidence, parent_rules in states:
                    for (fact_predicate, args), fact_evidence in known.items():
                        if fact_predicate != predicate:
                            continue
                        candidate = dict(bindings)
                        valid = True
                        for token, actual in zip((left, right), args):
                            resolved = _term(token, candidate)
                            if resolved is not None and resolved != actual:
                                valid = False
                                break
                            if token.startswith("?"):
                                candidate[token] = actual
                        if valid:
                            next_states.append((candidate, evidence | fact_evidence, parent_rules))
                states = next_states
            conclusion_args = conclusion.get("args", [])
            if len(conclusion_args) != 2:
                continue
            for bindings, evidence, parent_rules in states:
                args = tuple(_term(str(item), bindings) for item in conclusion_args)
                if None in args:
                    continue
                key = (str(conclusion.get("predicate", "")), (args[0], args[1]))
                before = set(known[key])
                known[key].update(evidence)
                if known[key] != before:
                    derivation[key] = parent_rules + [str(rule.get("id", "unnamed_rule"))]
                    changed = True
        if not changed:
            break
    if wanted in known and not proofs:
        proofs.append({
            "kind": "horn_derivation",
            "evidence_ids": sorted(known[wanted]),
            "rule_ids": derivation.get(wanted, []),
        })
    return proofs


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
    """Find sourced, bounded bidirectional bridge paths for an explicit target.

    ``seed`` is accepted for the common interface; tie-breaking is deterministic
    and does not use randomness.  No evaluation truth is read or accepted.
    """
    del seed
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if not target or not all(key in target and target[key] for key in ("subject", "object", "relation")):
        return _empty_result(budget, "explicit target subject, object, and relation are required")
    result = _empty_result(budget, "")
    result["unresolved"] = []
    cost = result["cost"]
    records: dict[str, Mapping[str, str]] = {}
    facts_by_id: dict[str, list[tuple[str, str, str, str]]] = {}
    for record in corpus:
        if "id" not in record or "text" not in record:
            raise ValueError("each memory must contain id and text")
        memory_id = str(record["id"])
        if not memory_id or memory_id in records:
            raise ValueError("memory IDs must be non-empty and unique")
        if not isinstance(record["text"], str):
            raise TypeError("memory text must be a string")
        records[memory_id] = record
        facts_by_id[memory_id] = _facts(record)
    cost["preprocessing_memories_scanned"] = len(records)
    if budget == 0:
        result["unresolved"].append({"reason": "budget exhausted before dual-end retrieval"})
        return result

    index = BM25Index(corpus)
    subject, obj, relation = (str(target["subject"]), str(target["object"]), str(target["relation"]))
    retrieved: set[str] = set()
    selected_facts: list[tuple[str, str, str, str]] = []
    trace: list[dict[str, Any]] = result["trace"]

    def keep(memory_id: str, reason: str, parents: Sequence[str], source: str) -> None:
        if memory_id not in retrieved:
            retrieved.add(memory_id)
            result["retrieved_ids"].append(memory_id)
            selected_facts.extend(facts_by_id[memory_id])
            trace.append({"memory_id": memory_id, "reason": reason, "parent_ids": list(parents), "source": source})

    for memory_id in initial_evidence_ids:
        if str(memory_id) in records:
            keep(str(memory_id), "caller supplied real initial evidence", [], "initial_evidence")
        else:
            result["unresolved"].append({"reason": "ignored unknown initial evidence ID", "memory_id": str(memory_id)})

    left_queue: deque[tuple[str, tuple[str, ...], tuple[str, ...], int]] = deque([(subject, (subject,), (), 0)])
    right_queue: deque[tuple[str, tuple[str, ...], tuple[str, ...], int]] = deque([(obj, (obj,), (), 0)])
    states: dict[str, dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]]] = {
        "left": defaultdict(list), "right": defaultdict(list)
    }
    states["left"][subject].append(((subject,), ()))
    states["right"][obj].append(((obj,), ()))
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    candidate_paths: list[dict[str, Any]] = []
    candidate_keys: set[tuple[str, ...]] = set()
    max_depth, max_paths_per_node, top_k = 4, 3, 8

    def join(side: str, node: str, nodes: tuple[str, ...], ids: tuple[str, ...]) -> None:
        other = "right" if side == "left" else "left"
        for other_nodes, other_ids in states[other].get(node, []):
            combined_ids = ids + tuple(item for item in other_ids if item not in ids)
            key = tuple(sorted(combined_ids))
            if not combined_ids or key in candidate_keys:
                continue
            path_nodes = nodes + tuple(reversed(other_nodes[:-1])) if side == "left" else other_nodes + tuple(reversed(nodes[:-1]))
            if len(path_nodes) != len(set(path_nodes)):
                continue
            candidate_keys.add(key)
            candidate_paths.append({"bridge": node, "nodes": list(path_nodes), "evidence_ids": list(combined_ids)})
            trace.append({"memory_id": combined_ids[-1], "reason": "spindle bridge joins independently sourced endpoint paths", "parent_ids": list(combined_ids[:-1]), "source": "recursive_bridge", "subgoal": {"left": subject, "right": obj}, "bridge": node})

    def retrieve(side: str, node: str, nodes: tuple[str, ...], ids: tuple[str, ...], phase: str) -> None:
        if cost["budget_used"] >= budget:
            result["unresolved"].append({"reason": "budget exhausted", "subgoal": node, "side": side})
            return
        ranked, scored = index.search_with_stats(f"{node} {relation}", top_k=top_k)
        cost["retrieval_calls"] += 1
        cost["scored_candidates"] += scored
        cost["budget_used"] += 1
        for item in ranked:
            keep(item.memory_id, f"{phase} BM25 association search from {node}", ids, "bm25")
            for left, predicate, right, memory_id in facts_by_id[item.memory_id]:
                if node not in (left, right):
                    continue
                neighbor = right if left == node else left
                if neighbor in nodes or len(nodes) - 1 >= max_depth:
                    continue
                state_key = (side, neighbor, nodes + (neighbor,))
                if state_key in seen:
                    continue
                seen.add(state_key)
                next_nodes, next_ids = nodes + (neighbor,), ids + (memory_id,)
                if len(states[side][neighbor]) >= max_paths_per_node:
                    continue
                states[side][neighbor].append((next_nodes, next_ids))
                (left_queue if side == "left" else right_queue).append((neighbor, next_nodes, next_ids, len(next_nodes) - 1))
                cost["expansion_steps"] += 1
                trace.append({"memory_id": memory_id, "reason": f"real {predicate} fact expands {node} to bridge candidate {neighbor}", "parent_ids": list(ids), "source": "exploration_arm", "subgoal": {"side": side, "from": node, "to": neighbor}, "bridge": neighbor})
                join(side, neighbor, next_nodes, next_ids)

    # Two independent first-round queries are deliberate even when one is weak.
    retrieve("left", subject, (subject,), (), "left endpoint")
    retrieve("right", obj, (obj,), (), "right endpoint")
    turn = "left"
    while cost["budget_used"] < budget and (left_queue or right_queue):
        queue = left_queue if turn == "left" else right_queue
        if queue:
            node, nodes, ids, _depth = queue.popleft()
            # Endpoint initial states have already received their dedicated query.
            if len(nodes) > 1:
                retrieve(turn, node, nodes, ids, "recursive subgoal")
        turn = "right" if turn == "left" else "left"

    if candidate_paths:
        result["unresolved"].append({"reason": "candidate bridge paths require supplied rules for proof", "candidate_paths": candidate_paths})
    if cost["budget_used"] >= budget and (left_queue or right_queue):
        result["unresolved"].append({"reason": "budget exhausted before all frontier states were explored"})
    if rules:
        if cost["budget_used"] < budget:
            cost["verification_calls"] += 1
            cost["budget_used"] += 1
            result["completed_proofs"] = _verified_proofs(target, rules, selected_facts)
        else:
            result["unresolved"].append({"reason": "no budget remained for rule verification"})
    if not result["completed_proofs"] and not candidate_paths:
        result["unresolved"].append({"reason": "no sourced bridge path was found"})
    return result
