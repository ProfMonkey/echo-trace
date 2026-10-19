"""Canonical facts shared by every retrieval method.

Methods may choose *which* memories to open; they never choose a private
predicate spelling or parse the same text differently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
import re


@dataclass(frozen=True)
class Fact:
    predicate: str
    args: tuple[str, ...]
    evidence_id: str

    def matches(self, predicate: str, args: tuple[str, ...]) -> bool:
        return self.predicate == predicate and self.args == args


CANONICAL_PREDICATES = {
    "uses", "located_in", "office_location", "assigned_to",
    "holds_credential", "jointly_authorizes", "leads", "office_in",
    "authorized_access",
}

# Canonicalise supported predicate aliases only after the source memory is
# opened. These aliases do not create facts and do not bypass retrieval budget.
ALIASES = {
    "holds": "holds_credential",
    "project_office": "office_in",
    "operates": "uses",
    "situated_at": "located_in",
    "office_at": "office_location",
    "works_on": "assigned_to",
    "carries_badge": "holds_credential",
    "grants_entry": "jointly_authorizes",
    "manages": "leads",
    "based_at": "office_in",
}


def canonical_predicate(name: str) -> str:
    name = ALIASES.get(name.strip().lower(), name.strip().lower())
    if name not in CANONICAL_PREDICATES:
        raise ValueError(f"Unknown predicate: {name}")
    return name


def fact(predicate: str, *args: str, evidence_id: str) -> Fact:
    return Fact(canonical_predicate(predicate), tuple(str(a).upper() for a in args), evidence_id)


_CALL = re.compile(r"(?P<pred>[a-z_]+)\((?P<args>[^)]*)\)", re.I)


def parse_memory(memory: dict[str, Any]) -> list[Fact]:
    """Parse one memory into canonical facts.

    Synthetic memories carry structured facts, while the regex route makes the
    public parser usable with compact text memories as well.
    """
    mid = str(memory["id"])
    raw = memory.get("facts")
    if raw is not None:
        out: list[Fact] = []
        for item in raw:
            if isinstance(item, Fact):
                out.append(Fact(item.predicate, item.args, mid))
            else:
                out.append(fact(item["predicate"], *item["args"], evidence_id=mid))
        return out
    out = []
    for m in _CALL.finditer(str(memory.get("text", ""))):
        args = tuple(a.strip() for a in m.group("args").split(",") if a.strip())
        out.append(fact(m.group("pred"), *args, evidence_id=mid))
    return out


def parse_corpus(memories: Iterable[dict[str, Any]]) -> dict[str, list[Fact]]:
    return {str(m["id"]): parse_memory(m) for m in memories}
