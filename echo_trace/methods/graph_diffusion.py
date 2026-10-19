"""Provenance-preserving local graph expansion for association evidence.

The parser deliberately recognizes only a small set of synthetic-corpus
templates.  It does not infer a relation from co-occurrence of entity IDs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import re
from typing import Any, Mapping, Sequence

from echo_trace.bm25 import BM25Index


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("uses", re.compile(r"\bPerson\s+(P\d+)\s+uses\s+workstation\s+(W\d+)\b", re.I)),
    ("located_in", re.compile(r"\bWorkstation\s+(W\d+)\s+is\s+located\s+in\s+building\s+(B\d+)\b", re.I)),
    ("leads", re.compile(r"\bPerson\s+(P\d+)\s+leads\s+project\s+(J\d+)\b", re.I)),
    ("project_office", re.compile(r"\bProject\s+(J\d+)\s+has\s+its\s+office\s+in\s+building\s+(B\d+)\b", re.I)),
    ("assigned_to", re.compile(r"\bPerson\s+(P\d+)\s+is\s+assigned\s+to\s+project\s+(J\d+)\b", re.I)),
    ("holds", re.compile(r"\bPerson\s+(P\d+)\s+holds\s+credential\s+(C\d+)\b", re.I)),
    ("jointly_authorizes", re.compile(r"\bProject\s+(J\d+)\s+and\s+credential\s+(C\d+)\s+jointly\s+authorize\s+access\s+to\s+building\s+(B\d+)\b", re.I)),
    ("office_location", re.compile(r"\bPerson\s+(P\d+)\s+office\s+location\s+is\s+building\s+(B\d+)\b", re.I)),
)
_PERSON_RE = re.compile(r"\bP\d+\b", re.I)
_BUILDING_RE = re.compile(r"\bB\d+\b", re.I)


@dataclass(frozen=True)
class _Edge:
    predicate: str
    args: tuple[str, ...]
    memory_id: str
    text: str


def _extract_edges(memory_id: str, text: str) -> list[_Edge]:
    """Extract only explicitly supported English synthetic-corpus relations."""
    edges: list[_Edge] = []
    for predicate, pattern in _PATTERNS:
        match = pattern.search(text)
        if match:
            edges.append(_Edge(predicate, tuple(match.groups()), memory_id, match.group(0)))
    return edges


def _target_from_query(query: str) -> dict[str, str] | None:
    persons = sorted({item.upper() for item in _PERSON_RE.findall(query)})
    buildings = sorted({item.upper() for item in _BUILDING_RE.findall(query)})
    if len(persons) == 1 and len(buildings) == 1:
        return {"subject": persons[0], "object": buildings[0], "relation": "office_location"}
    return None


def _rule_proofs(
    target: Mapping[str, str], edges: Sequence[_Edge], rules: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return only Horn-rule proofs grounded in retrieved sourced edges."""
    wanted = (str(target.get("relation", "")), str(target.get("subject", "")), str(target.get("object", "")))
    if not all(wanted):
        return []
    facts = [(edge.predicate, edge.args, edge.memory_id) for edge in edges]
    proofs: list[dict[str, Any]] = []

    # An explicitly parsed direct fact is a proof without a supplied rule.
    for predicate, args, memory_id in facts:
        if (predicate, *args) == wanted:
            proofs.append({"kind": "direct_fact", "evidence_ids": [memory_id], "relation": predicate})

    for rule in rules:
        conclusion = rule.get("conclusion")
        premises = rule.get("premises")
        if not isinstance(conclusion, Mapping) or not isinstance(premises, Sequence):
            continue
        conclusion_predicate = str(conclusion.get("predicate", ""))
        conclusion_args = conclusion.get("args")
        if conclusion_predicate != wanted[0] or not isinstance(conclusion_args, Sequence):
            continue

        def bind(term: Any, value: str, bindings: dict[str, str]) -> dict[str, str] | None:
            term = str(term)
            if term.startswith("?"):
                previous = bindings.get(term)
                if previous is not None and previous != value:
                    return None
                updated = dict(bindings)
                updated[term] = value
                return updated
            return dict(bindings) if term == value else None

        states: list[tuple[dict[str, str], list[str]]] = [({}, [])]
        for premise in premises:
            if not isinstance(premise, Mapping):
                states = []
                break
            predicate = str(premise.get("predicate", ""))
            terms = premise.get("args")
            if not isinstance(terms, Sequence):
                states = []
                break
            next_states: list[tuple[dict[str, str], list[str]]] = []
            for bindings, evidence_ids in states:
                for fact_predicate, fact_args, memory_id in facts:
                    if fact_predicate != predicate or len(fact_args) != len(terms):
                        continue
                    candidate = dict(bindings)
                    for term, value in zip(terms, fact_args):
                        candidate = bind(term, value, candidate)
                        if candidate is None:
                            break
                    if candidate is not None:
                        next_states.append((candidate, evidence_ids + [memory_id]))
            states = next_states
        for bindings, evidence_ids in states:
            values = [bindings.get(str(term), str(term)) for term in conclusion_args]
            if tuple([conclusion_predicate, *values]) == wanted:
                proofs.append({
                    "kind": "rule",
                    "rule_id": str(rule.get("id", "unnamed_rule")),
                    "evidence_ids": list(dict.fromkeys(evidence_ids)),
                    "relation": conclusion_predicate,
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
    """Expand sourced local relations from BM25, explicit IDs, and target endpoints.

    ``budget`` counts one BM25 query, one inspected graph edge, and one proof
    verification.  Graph construction is offline preprocessing and is reported
    separately.  ``seed`` is accepted for the shared interface; ordering is
    deterministic and does not require randomness.
    """
    del seed
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(budget, int):
        raise TypeError("budget must be an integer")
    if budget < 0:
        raise ValueError("budget must be non-negative")

    records: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for record in corpus:
        if "id" not in record or "text" not in record:
            raise ValueError("each memory must contain 'id' and 'text'")
        memory_id, text = str(record["id"]), record["text"]
        if not memory_id or memory_id in seen_ids:
            raise ValueError("memory ids must be non-empty and unique")
        if not isinstance(text, str):
            raise TypeError("memory text must be a string")
        seen_ids.add(memory_id)
        records.append((memory_id, text))

    edges: list[_Edge] = []
    edges_by_memory: dict[str, list[_Edge]] = defaultdict(list)
    adjacency: dict[str, list[int]] = defaultdict(list)
    for memory_id, text in records:
        for edge in _extract_edges(memory_id, text):
            edge_index = len(edges)
            edges.append(edge)
            edges_by_memory[memory_id].append(edge)
            for node in edge.args:
                adjacency[node].append(edge_index)
    for node in adjacency:
        adjacency[node].sort(key=lambda index: (edges[index].memory_id, edges[index].predicate, edges[index].args))

    effective_target = dict(target) if target is not None else _target_from_query(query)
    subject = str(effective_target.get("subject", "")) if effective_target else ""
    obj = str(effective_target.get("object", "")) if effective_target else ""
    remaining = budget
    cost = {
        "preprocessing_memories_scanned": len(records), "retrieval_calls": 0,
        "scored_candidates": 0, "expansion_steps": 0, "verification_calls": 0,
        "budget_used": 0, "budget_limit": budget,
    }
    retrieved_ids: list[str] = []
    trace: list[dict[str, Any]] = []
    selected_edges: list[_Edge] = []
    selected_edge_keys: set[tuple[str, str, tuple[str, ...]]] = set()

    def retain(memory_id: str, reason: str, parents: Sequence[str], source: str) -> None:
        if memory_id not in retrieved_ids:
            retrieved_ids.append(memory_id)
            trace.append({"memory_id": memory_id, "reason": reason, "parent_ids": list(parents), "source": source})
        for edge in edges_by_memory.get(memory_id, []):
            key = (edge.memory_id, edge.predicate, edge.args)
            if key not in selected_edge_keys:
                selected_edge_keys.add(key)
                selected_edges.append(edge)

    seed_nodes: dict[str, list[str]] = {}
    for memory_id in initial_evidence_ids:
        memory_id = str(memory_id)
        if memory_id in seen_ids:
            retain(memory_id, "caller supplied an existing seed evidence ID", [], "initial_evidence")
            for edge in edges_by_memory.get(memory_id, []):
                for node in edge.args:
                    seed_nodes.setdefault(node, [memory_id])
    if remaining > 0 and records:
        index = BM25Index([{"id": memory_id, "text": text} for memory_id, text in records])
        results, candidate_count = index.search_with_stats(query, top_k=10)
        cost["retrieval_calls"] = 1
        cost["scored_candidates"] = candidate_count
        cost["budget_used"] += 1
        remaining -= 1
        for result in results:
            retain(result.memory_id, "BM25 seed candidate for the query", [], "bm25")
            for edge in edges_by_memory.get(result.memory_id, []):
                for node in edge.args:
                    seed_nodes.setdefault(node, [result.memory_id])
    if subject:
        seed_nodes.setdefault(subject, [])
    if obj:
        seed_nodes.setdefault(obj, [])

    node_paths: dict[str, list[str]] = {node: list(path) for node, path in seed_nodes.items()}
    frontier: list[tuple[int, int, str, int]] = []
    queued_edges: set[int] = set()

    def queue_node(node: str, depth: int) -> None:
        for edge_index in adjacency.get(node, []):
            if edge_index in queued_edges:
                continue
            queued_edges.add(edge_index)
            edge = edges[edge_index]
            target_touch = 0 if subject in edge.args or obj in edge.args else 1
            heapq.heappush(frontier, (target_touch, depth, edge.memory_id, edge_index))

    for node in sorted(node_paths):
        queue_node(node, 0)
    while frontier and remaining > 0:
        _, depth, _, edge_index = heapq.heappop(frontier)
        edge = edges[edge_index]
        parent_paths = [node_paths[node] for node in edge.args if node in node_paths]
        parent_ids = min(parent_paths, key=lambda path: (len(path), path)) if parent_paths else []
        already_retained = edge.memory_id in retrieved_ids
        retain(edge.memory_id, "sourced relation expanded from a local graph node", parent_ids, "graph")
        if already_retained:
            trace.append({
                "memory_id": edge.memory_id,
                "reason": "sourced relation inspected during local graph expansion",
                "parent_ids": list(parent_ids),
                "source": "graph",
            })
        cost["expansion_steps"] += 1
        cost["budget_used"] += 1
        remaining -= 1
        for node in edge.args:
            if node not in node_paths:
                node_paths[node] = parent_ids + [edge.memory_id]
                queue_node(node, depth + 1)

    completed_proofs: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    if effective_target and subject and obj and str(effective_target.get("relation", "")):
        if remaining > 0:
            cost["verification_calls"] = 1
            cost["budget_used"] += 1
            completed_proofs = _rule_proofs(effective_target, selected_edges, rules or ())
        else:
            unresolved.append({"target": effective_target, "reason": "budget exhausted before verification"})
        if not completed_proofs and not unresolved:
            unresolved.append({"target": effective_target, "reason": "no sourced direct fact or supplied rule proof was found"})
    elif effective_target is None:
        unresolved.append({"reason": "target endpoints could not be determined deterministically"})

    return {
        "method": "local_graph_diffusion",
        "retrieved_ids": retrieved_ids,
        "cost": cost,
        "trace": trace,
        "completed_proofs": completed_proofs,
        "unresolved": unresolved,
    }
