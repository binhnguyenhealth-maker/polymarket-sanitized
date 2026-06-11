"""Append-only JSONL ledger helpers for read-only autotrade scans."""
from __future__ import annotations

import json
import os
import uuid
from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

PHASE_A_EVENT_TYPES = {
    "market_snapshot",
    "orderbook_top",
    "account_snapshot",
    "position_snapshot",
    "funding_snapshot",
    "open_order_snapshot",
    "fill_snapshot",
    "scan_error",
}


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def event_to_jsonable(event_type: str, payload: Any, source: str) -> dict[str, Any]:
    if event_type not in PHASE_A_EVENT_TYPES:
        raise ValueError(f"unsupported Phase A event_type: {event_type}")
    if not source:
        raise ValueError("source must be non-empty")
    return {
        "schema_version": SCHEMA_VERSION,
        "event_type": event_type,
        "event_id": uuid.uuid4().hex,
        "created_at_ms": _now_ms(),
        "source": source,
        "payload": _jsonable(payload),
    }


def append_event(path: str | Path, event: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(_jsonable(event), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    fd = os.open(target, flags, 0o644)
    try:
        os.write(fd, encoded)
        os.fsync(fd)
    finally:
        os.close(fd)


def stream_events(path: str | Path) -> Iterable[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)


def tail_events(path: str | Path, limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    events: deque[dict[str, Any]] = deque(maxlen=limit)
    for event in stream_events(path):
        events.append(event)
    return list(events)
