"""G: direct lexical retrieval + backward AND/OR proof-state search.

The method combines A's raw-text candidate discovery with F's shared proof
engine and D-style backward subgoal generation. Relation surface variants are
used only to retrieve raw text; a fact can support a proof only after its memory
has been opened and parsed by the shared access gateway.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..budget import SearchBudget
from ..fact_parser import Fact
from ..proof_engine import Atom, ProofEngine, Rule, _unify
from .common import PreparedCorpus, _tokens, finalise, proof_if_available, target_atom


# Retrieval-only surface forms. They do not become facts or proof rules.
# Keep this list explicit and auditable; it is not a claim of general semantic
# understanding. The shared parser canonicalises supported aliases after open.
_RELATION_SURFACES: dict[str, tuple[str, ...]] = {
    "uses": ("uses", "operates", "works at workstation", "uses workstation"),
    "located_in": ("located_in", "located in", "situated_at", "situated at", "is located in"),
    "office_location": ("office_location", "office location", "office_at", "office at", "work location"),
    "assigned_to": ("assigned_to", "assigned to", "works_on", "works on"),
    "holds_credential": ("holds_credential", "holds credential", "carries_badge", "carries badge", "has credential"),
    "jointly_authorizes": ("jointly_authorizes", "jointly authorizes", "grants_entry", "grants entry", "grants access"),
    "leads": ("leads", "manages", "heads"),
    "office_in": ("office_in", "office in", "based_at", "based at", "has office in"),
    "authorized_access": ("authorized_access", "authorized access", "access authorized"),
}

_DIRECT_PROBE_CAP = 2
_MAX_STATES_PER_RULE = 64


@dataclass
class _Task:
    rule: Rule
    premise_index: int
    env: dict[str, str]
    candidates: list[str]
    cursor: int = 0


def _grounded_args(atom: Atom, env: dict[str, str]) -> list[str]:
    """Return constants and bound variables, omitting unknown variables."""
    values: list[str] = []
    for value in atom.args:
        if value.startswith("?"):
            if value in env:
                values.append(env[value])
        else:
            values.append(value)
    return values


def _query_sets(atom: Atom, env: dict[str, str]) -> list[frozenset[str]]:
    args = _grounded_args(atom, env)
    surfaces = _RELATION_SURFACES.get(
        atom.predicate, (atom.predicate, atom.predicate.replace("_", " "))
    )
    variants: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for surface in surfaces:
        wanted = frozenset(_tokens(" ".join([surface, *args])))
        if wanted and wanted not in seen:
            seen.add(wanted)
            variants.append(wanted)
    return variants


def _ranked_candidates(
    prepared: PreparedCorpus,
    atom: Atom,
    env: dict[str, str],
    *,
    direct_fallback: bool = False,
) -> list[str]:
    """Rank raw-text IDs against relation aliases without parsing any memory.

    A candidate matching more surface variants ranks first. If a direct query
    has no relation-surface match, a low-confidence endpoint-only fallback
    permits lexical discovery of an unfamiliar direct wording. Subgoal queries
    do not use this fallback, which prevents them from degenerating into broad
    endpoint searches.
    """
    variants = _query_sets(atom, env)
    endpoint_tokens = frozenset(_tokens(" ".join(_grounded_args(atom, env))))
    ranked: list[tuple[int, int, int, str]] = []

    for memory_id, tokens in prepared.text_tokens.items():
        matches = [wanted for wanted in variants if wanted <= tokens]
        if matches:
            ranked.append((
                0,
                -len(matches),
                -max(len(wanted) for wanted in matches),
                memory_id,
            ))
        elif direct_fallback and endpoint_tokens and endpoint_tokens <= tokens:
            ranked.append((1, 0, 0, memory_id))

    ranked.sort()
    return [item[3] for item in ranked]


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    """Run G under the V3 strict-access contract.

    1. Probe direct evidence using lexical and relation-surface variants.
    2. Backward-chain from the target into alternative rule premises.
    3. Prioritise newly grounded next premises, while round-robin scheduling
       alternative rules so one dead-end branch cannot monopolise the queue.
    4. Verify only facts belonging to opened memories.
    """
    if not isinstance(max_opened_memories, int) or max_opened_memories < 0:
        raise ValueError("max_opened_memories must be a non-negative integer")

    budget = SearchBudget(max_opened_memories=max_opened_memories)
    wanted = target_atom(target)
    engine = ProofEngine()

    # Stage 1: direct lexical retrieval (A-style). Endpoint-only candidates are
    # a fallback, and are probed only briefly before rule-guided search begins.
    direct_ids = _ranked_candidates(prepared, wanted, {}, direct_fallback=True)
    direct_cap = min(_DIRECT_PROBE_CAP, max_opened_memories)
    for memory_id in direct_ids[:direct_cap]:
        opened = prepared.open(memory_id, budget)
        if opened is None:
            break
        proof = proof_if_available(prepared, target, budget)
        if proof:
            return finalise(prepared, target, budget, proof)

    # Stage 2: backward proof-state search (D + F). Facts are never read from
    # text_tokens; only PreparedCorpus.open() supplies parseable facts.
    queue: deque[_Task] = deque()
    scheduled: set[tuple[str, int, tuple[tuple[str, str], ...]]] = set()
    state_counts: dict[tuple[str, int], int] = {}

    def enqueue(rule: Rule, premise_index: int, env: dict[str, str], *, priority: bool) -> None:
        state_key = (rule.name, premise_index, tuple(sorted(env.items())))
        if state_key in scheduled:
            return
        count_key = (rule.name, premise_index)
        if state_counts.get(count_key, 0) >= _MAX_STATES_PER_RULE:
            return
        premise = rule.premises[premise_index]
        if not budget.expand():
            return
        candidates = _ranked_candidates(prepared, premise, env)
        if not candidates:
            return
        scheduled.add(state_key)
        state_counts[count_key] = state_counts.get(count_key, 0) + 1
        task = _Task(rule, premise_index, dict(env), candidates)
        if priority:
            queue.appendleft(task)
        else:
            queue.append(task)

    for rule, base_env in engine.relevant_rules(wanted):
        if max_opened_memories == 0:
            break
        enqueue(rule, 0, base_env, priority=False)

    while queue and len(budget.opened_ids) < max_opened_memories:
        task = queue.popleft()
        if task.cursor >= len(task.candidates):
            continue

        memory_id = task.candidates[task.cursor]
        task.cursor += 1
        opened = prepared.open(memory_id, budget)
        if opened is None:
            break

        proof = proof_if_available(prepared, target, budget)
        if proof:
            return finalise(prepared, target, budget, proof)

        premise = task.rule.premises[task.premise_index]
        for fact in opened:
            if fact.predicate != premise.predicate:
                continue
            extended = _unify(premise.args, fact.args, task.env)
            if extended is None:
                continue
            next_index = task.premise_index + 1
            if next_index < len(task.rule.premises):
                # A grounded bridge immediately prioritises its dependent
                # premise (e.g. uses(P,W) -> located_in(W,B)).
                enqueue(task.rule, next_index, extended, priority=True)

        if task.cursor < len(task.candidates):
            queue.append(task)

    return finalise(prepared, target, budget)
