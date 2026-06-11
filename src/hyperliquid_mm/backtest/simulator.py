from __future__ import annotations

from collections.abc import Iterable

from hyperliquid_mm.backtest.replay import ReplayEvent


class ReplaySimulator:
    """Placeholder replay hook for the same event shape consumed by the live runner."""

    def __init__(self, events: Iterable[ReplayEvent]) -> None:
        self.events = events

    def count_events(self) -> int:
        return sum(1 for _ in self.events)
