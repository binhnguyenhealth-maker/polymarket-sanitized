from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class RuntimeMetrics:
    events_seen: int = 0
    decisions_logged: int = 0
    fills_seen: int = 0
