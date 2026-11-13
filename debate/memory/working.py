"""L0 working memory: bounded, token-budgeted verbatim window of the most recent turns.

Bounded history is deliberate: besides latency, limiting how much interaction history agents can
access reduced emergent collusion in long-horizon two-agent settings (arXiv:2609.24967)."""
from __future__ import annotations

from collections import deque

from .store import Turn


def est_tokens(text: str) -> int:
    return len(text) // 4 + 8


class WorkingMemory:
    def __init__(self, max_turns: int, token_budget: int) -> None:
        self.max_turns = max_turns
        self.token_budget = token_budget
        self.turns: deque[Turn] = deque()

    def add(self, t: Turn) -> list[Turn]:
        self.turns.append(t)
        evicted: list[Turn] = []
        while len(self.turns) > 2 and (len(self.turns) > self.max_turns or self.tokens() > self.token_budget):
            evicted.append(self.turns.popleft())
        return evicted

    def tokens(self) -> int:
        return sum(est_tokens(t.text) for t in self.turns)

    def window(self) -> list[Turn]:
        return list(self.turns)

    def turn_numbers(self) -> set[int]:
        return {t.turn_no for t in self.turns}

    def clear(self) -> None:
        self.turns.clear()
