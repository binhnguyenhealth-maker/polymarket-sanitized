"""Read-only autotrade scan runner."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from polybot.autotrade.config import AutotradeConfig
from polybot.autotrade.ledger import append_event, event_to_jsonable
from polybot.venues.lighter import LighterReadOnlyAdapter

EVENT_FILES = {
    "market_snapshot": "lighter_market_snapshots.jsonl",
    "orderbook_top": "lighter_orderbook_top.jsonl",
    "account_snapshot": "lighter_account_snapshots.jsonl",
    "position_snapshot": "lighter_position_snapshots.jsonl",
    "funding_snapshot": "lighter_funding_snapshots.jsonl",
    "open_order_snapshot": "lighter_open_orders.jsonl",
    "fill_snapshot": "lighter_fills.jsonl",
    "scan_error": "lighter_scan_errors.jsonl",
}


@dataclass(slots=True)
class ScanSummary:
    venue: str
    data_dir: Path
    event_counts: dict[str, int]
    errors: int = 0

    @property
    def total_events(self) -> int:
        return sum(self.event_counts.values())


def _event_path(data_dir: Path, event_type: str) -> Path:
    return data_dir / EVENT_FILES[event_type]


def _append(data_dir: Path, event_type: str, payload: Any, source: str, counts: dict[str, int]) -> None:
    event = event_to_jsonable(event_type, payload, source)
    append_event(_event_path(data_dir, event_type), event)
    counts[event_type] = counts.get(event_type, 0) + 1


def _build_adapter(
    config: AutotradeConfig,
    adapter_factory: Callable[..., Any] | type[LighterReadOnlyAdapter],
) -> Any:
    if hasattr(adapter_factory, "from_config"):
        return adapter_factory.from_config(config)
    return adapter_factory(config)


def run_scan(
    config: AutotradeConfig,
    *,
    adapter_factory: Callable[..., Any] | type[LighterReadOnlyAdapter] | None = None,
) -> ScanSummary:
    config.require_lighter_readonly()
    data_dir = config.data_dir
    counts: dict[str, int] = {}
    errors = 0

    adapter = _build_adapter(config, adapter_factory or LighterReadOnlyAdapter)

    markets = adapter.load_markets()
    for market in markets:
        _append(data_dir, "market_snapshot", market, "lighter", counts)

    account = adapter.get_account_snapshot()
    _append(data_dir, "account_snapshot", account, "lighter", counts)

    for position in adapter.get_positions():
        _append(data_dir, "position_snapshot", position, "lighter", counts)

    for order in adapter.get_open_orders(symbols=config.symbols):
        _append(data_dir, "open_order_snapshot", order, "lighter", counts)

    for fill in adapter.get_recent_fills():
        _append(data_dir, "fill_snapshot", fill, "lighter", counts)

    for symbol in config.symbols:
        for event_type, fetch in (
            ("funding_snapshot", adapter.get_funding),
            ("orderbook_top", adapter.get_orderbook_top),
        ):
            try:
                _append(data_dir, event_type, fetch(symbol), "lighter", counts)
            except Exception as exc:  # noqa: BLE001 - scan should journal symbol-level read failures.
                errors += 1
                _append(
                    data_dir,
                    "scan_error",
                    {
                        "venue": config.venue,
                        "symbol": symbol,
                        "event_type": event_type,
                        "error_type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "lighter",
                    counts,
                )

    return ScanSummary(venue=config.venue, data_dir=data_dir, event_counts=counts, errors=errors)
