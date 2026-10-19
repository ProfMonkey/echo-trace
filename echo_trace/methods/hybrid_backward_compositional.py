"""G: direct lexical retrieval + backward AND/OR proof-state search.

The method combines A's raw-text candidate discovery with F's shared proof
engine and D-style backward subgoal generation. Relation surface variants are
used only to retrieve raw text; a fact can support a proof only after its memory
has been opened and parsed by the shared access gateway.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from ..budget import SearchBudget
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
_MAX_STATES_PER_RULE = 256


@dataclass
class _CandidateTask:
    branch_index: int
    envs: list[dict[str, str]]
    candidates: list[str]
    cursor: int = 0


@dataclass
class _Branch:
    rule: Rule
    premise_index: int
    states: list[dict[str, str]]
    next_states: list[dict[str, str]] = field(default_factory=list)
    pending_tasks: int = 0
    done: bool = False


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


def _intersection_for_tokens(
    wanted: frozenset[str],
    postings: dict[str, set[str]],
) -> set[str]:
    """Return raw-text IDs containing every query token using an inverted index."""
    lists = [postings.get(token, set()) for token in wanted]
    if not lists or any(not values for values in lists):
        return set()
    lists.sort(key=len)
    result = set(lists[0])
    for values in lists[1:]:
        result.intersection_update(values)
        if not result:
            break
    return result


def _ranked_candidates(
    atom: Atom,
    env: dict[str, str],
    postings: dict[str, set[str]],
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
    matched_lengths: dict[str, list[int]] = defaultdict(list)
    for wanted in variants:
        for memory_id in _intersection_for_tokens(wanted, postings):
            matched_lengths[memory_id].append(len(wanted))

    ranked: list[tuple[int, int, int, str]] = [
        (0, -len(lengths), -max(lengths), memory_id)
        for memory_id, lengths in matched_lengths.items()
    ]

    if direct_fallback:
        endpoint_tokens = frozenset(_tokens(" ".join(_grounded_args(atom, env))))
        if endpoint_tokens:
            for memory_id in _intersection_for_tokens(endpoint_tokens, postings):
                if memory_id not in matched_lengths:
                    ranked.append((1, 0, 0, memory_id))

    ranked.sort()
    return [item[3] for item in ranked]


def _dedupe_envs(envs: list[dict[str, str]]) -> list[dict[str, str]]:
    unique: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
    for env in envs:
        unique.setdefault(tuple(sorted(env.items())), env)
        if len(unique) >= _MAX_STATES_PER_RULE:
            break
    return list(unique.values())


def search(prepared: PreparedCorpus, target: dict, *, max_opened_memories: int) -> dict:
    """Run G under the V3 strict-access contract.

    1. Probe direct evidence using lexical and relation-surface variants.
    2. Backward-chain from the target into alternative rule premises.
    3. Treat each rule as an OR branch and each rule's premises as AND steps.
       Candidate openings are interleaved across branches.
    4. Before retaining a newly bound state, check whether the next missing
       premise has any raw-text candidate. This backward constraint propagation
       prunes impossible bridges without reading or parsing unopened facts.
    5. Verify only facts belonging to opened memories.
    """
    if not isinstance(max_opened_memories, int) or max_opened_memories < 0:
        raise ValueError("max_opened_memories must be a non-negative integer")

    budget = SearchBudget(max_opened_memories=max_opened_memories)
    wanted = target_atom(target)
    engine = ProofEngine()

    # This is a raw-text inverted index only. It contains no parsed facts and
    # is rebuilt for the current search session so no method/session state leaks.
    postings: dict[str, set[str]] = defaultdict(set)
    for memory_id, tokens in prepared.text_tokens.items():
        for token in tokens:
            postings[token].add(memory_id)

    ranking_cache: dict[tuple[bool, tuple[tuple[str, ...], ...]], list[str]] = {}
    expanded_queries: set[tuple[bool, tuple[tuple[str, ...], ...]]] = set()

    def signature(atom: Atom, env: dict[str, str]) -> tuple[tuple[str, ...], ...]:
        return tuple(sorted(tuple(sorted(query)) for query in _query_sets(atom, env)))

    def ranked(
        atom: Atom,
        env: dict[str, str],
        *,
        direct_fallback: bool = False,
        count_expansion: bool = False,
    ) -> list[str]:
        key = (direct_fallback, signature(atom, env))
        if count_expansion and key not in expanded_queries:
            if not budget.expand():
                return []
            expanded_queries.add(key)
        if key not in ranking_cache:
            ranking_cache[key] = _ranked_candidates(
                atom, env, postings, direct_fallback=direct_fallback
            )
        return ranking_cache[key]

    # Stage 1: direct lexical retrieval (A-style). Endpoint-only candidates are
    # a fallback, and are probed only briefly before rule-guided search begins.
    direct_ids = ranked(wanted, {}, direct_fallback=True)
    direct_cap = min(_DIRECT_PROBE_CAP, max_opened_memories)
    for memory_id in direct_ids[:direct_cap]:
        opened = prepared.open(memory_id, budget)
        if opened is None:
            break
        proof = proof_if_available(prepared, target, budget)
        if proof:
            return finalise(prepared, target, budget, proof)

    # Stage 2: backward proof-state search (D + F). The shared access gateway
    # is the only source of facts; ranking never inspects structured fact data.
    branches: list[_Branch] = [
        _Branch(rule=rule, premise_index=0, states=[base_env])
        for rule, base_env in engine.relevant_rules(wanted)
        if rule.premises
    ]
    queue: deque[_CandidateTask] = deque()

    def start_stage(branch_index: int) -> None:
        branch = branches[branch_index]
        if branch.done or branch.premise_index >= len(branch.rule.premises):
            branch.done = True
            return

        premise = branch.rule.premises[branch.premise_index]
        groups: dict[tuple[tuple[str, ...], ...], list[dict[str, str]]] = {}
        for env in _dedupe_envs(branch.states):
            groups.setdefault(signature(premise, env), []).append(env)

        tasks: list[_CandidateTask] = []
        for query_signature, envs in groups.items():
            candidates = ranked(premise, envs[0], count_expansion=True)
            if candidates:
                tasks.append(_CandidateTask(
                    branch_index=branch_index,
                    envs=_dedupe_envs(envs),
                    candidates=candidates,
                ))

        if not tasks:
            branch.done = True
            return
        branch.pending_tasks = len(tasks)
        for task in tasks:
            queue.append(task)

    def finish_task(branch_index: int) -> None:
        branch = branches[branch_index]
        branch.pending_tasks -= 1
        if branch.pending_tasks > 0 or branch.done:
            return

        next_states = _dedupe_envs(branch.next_states)
        branch.next_states = []
        if not next_states or branch.premise_index + 1 >= len(branch.rule.premises):
            branch.done = True
            return
        branch.premise_index += 1
        branch.states = next_states
        start_stage(branch_index)

    for branch_index in range(len(branches)):
        if max_opened_memories == 0:
            branches[branch_index].done = True
            continue
        start_stage(branch_index)

    while queue and len(budget.opened_ids) < max_opened_memories:
        task = queue.popleft()
        branch = branches[task.branch_index]
        if branch.done or task.cursor >= len(task.candidates):
            continue

        memory_id = task.candidates[task.cursor]
        task.cursor += 1
        opened = prepared.open(memory_id, budget)
        if opened is None:
            break

        proof = proof_if_available(prepared, target, budget)
        if proof:
            return finalise(prepared, target, budget, proof)

        premise = branch.rule.premises[branch.premise_index]
        next_index = branch.premise_index + 1
        next_premise = (
            branch.rule.premises[next_index]
            if next_index < len(branch.rule.premises)
            else None
        )
        existing = {tuple(sorted(state.items())) for state in branch.next_states}

        for item in opened:
            if item.predicate != premise.predicate:
                continue
            for env in task.envs:
                extended = _unify(premise.args, item.args, env)
                if extended is None:
                    continue

                # Backward constraint propagation: only keep a binding if the
                # next AND-premise has at least one raw-text candidate. The
                # candidate remains unopened and cannot support a proof yet.
                if next_premise is not None and not ranked(
                    next_premise, extended, count_expansion=True
                ):
                    continue

                state_key = tuple(sorted(extended.items()))
                if state_key not in existing and len(branch.next_states) < _MAX_STATES_PER_RULE:
                    branch.next_states.append(extended)
                    existing.add(state_key)

        if task.cursor < len(task.candidates):
            queue.append(task)
        else:
            finish_task(task.branch_index)

    return finalise(prepared, target, budget)
