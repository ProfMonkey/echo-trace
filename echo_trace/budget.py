from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SearchBudget:
    """Comparable V2 cost model: opening a new memory is the binding budget."""
    max_opened_memories: int
    max_expansions: int = 10_000
    # Entailment may be checked after each newly opened memory.  It is not an
    # opened-memory cost, but remains visible as a separate reported cost.
    max_verifications: int = 10_000
    opened_ids: list[str] = field(default_factory=list)
    expansions: int = 0
    verifications: int = 0

    def open(self, memory_id: str) -> bool:
        if memory_id in self.opened_ids:
            return True
        if len(self.opened_ids) >= self.max_opened_memories:
            return False
        self.opened_ids.append(memory_id)
        return True

    def expand(self) -> bool:
        if self.expansions >= self.max_expansions:
            return False
        self.expansions += 1
        return True

    def verify(self) -> bool:
        if self.verifications >= self.max_verifications:
            return False
        self.verifications += 1
        return True
