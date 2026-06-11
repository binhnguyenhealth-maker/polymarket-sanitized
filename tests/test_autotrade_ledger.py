from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from polybot.autotrade.ledger import append_event, event_to_jsonable, stream_events, tail_events


@dataclass
class Payload:
    symbol: str
    value: float


def test_ledger_appends_valid_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "ledger" / "events.jsonl"
    event = event_to_jsonable("market_snapshot", Payload("BTC", 1.0), "test")

    append_event(path, event)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    decoded = json.loads(lines[0])
    assert decoded["schema_version"] == 1
    assert decoded["event_type"] == "market_snapshot"
    assert decoded["event_id"]
    assert decoded["source"] == "test"
    assert decoded["payload"] == {"symbol": "BTC", "value": 1.0}


def test_ledger_streams_and_tails_line_by_line(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    for idx in range(5):
        append_event(path, event_to_jsonable("scan_error", {"idx": idx}, "test"))

    streamed = stream_events(path)
    assert iter(streamed) is streamed
    assert [event["payload"]["idx"] for event in streamed] == [0, 1, 2, 3, 4]
    assert [event["payload"]["idx"] for event in tail_events(path, 2)] == [3, 4]
    assert tail_events(path, 0) == []
