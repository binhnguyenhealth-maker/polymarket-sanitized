from __future__ import annotations

from collections import deque


class RollingCounter:
    def __init__(self, window_ms: int) -> None:
        self.window_ms = window_ms
        self._events: deque[int] = deque()

    def add(self, timestamp_ms: int) -> None:
        self._events.append(timestamp_ms)
        self.count(timestamp_ms)

    def count(self, timestamp_ms: int) -> int:
        cutoff = timestamp_ms - self.window_ms
        while self._events and self._events[0] < cutoff:
            self._events.popleft()
        return len(self._events)
