"""Direction blocklist regression tests (ships 2026-04-22).

Ships alongside the BUY_YES conservative shut-off. 402-trade shadow
backtest (scripts/ev_filter_shadow_backtest.py) showed ALL BUY_YES
subsets (full n=161, filter-keep n=34, filter-reject n=127) lose
money. Until the loss mechanism is explained (separate diagnostic
report), BUY_YES signals are converted to PASS via
StrategyConfig.direction_blocklist.

These tests lock the gate in place and verify:
1. BUY_YES signals are blocked when BUY_YES in direction_blocklist
2. BUY_NO signals still fire normally
3. Empty blocklist preserves pre-shutoff behavior (backward compat)
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import polybot.research.paper_trading_engine as engine_module
from polybot.research.five_min_recorder import MarketInfo, WindowBuffer
from polybot.research.paper_trade_store import PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine
from polybot.research.strategy_config import StrategyConfig, Signal


@dataclass
class _FakeStrategy(StrategyConfig):
    injected: Signal | None = None

    def generate_all_signals(self, snap, bias_tracker=None):
        return {"momentum": self.injected or Signal("PASS", 0.0, 0.0)}


def _market(slug: str, window_start: datetime) -> MarketInfo:
    return MarketInfo(
        market_id=f"m-{slug}",
        condition_id=f"c-{slug}",
        slug=slug,
        yes_token_id=f"y-{slug}",
        no_token_id=f"n-{slug}",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=5),
        asset="btc",
        duration_minutes=5,
        resolution_source="binance",
    )


def _buf(market: MarketInfo, bid: float, ask: float) -> WindowBuffer:
    ws_ms = int(market.window_start.timestamp() * 1000)
    b = WindowBuffer(market)
    for secs, px in [(0, 100_000.0), (60, 100_500.0), (120, 101_000.0)]:
        b.add_binance_trade(ws_ms + secs * 1000, px, 1.0)
    for secs in (0, 60, 120):
        b.add_polymarket_update(ws_ms + secs * 1000, bid, ask, 200.0, 200.0)
    b.add_chainlink_price(ws_ms, 100_000.0)
    return b


_SENTINEL = object()


def _make_engine(
    tmp_path: Path,
    direction_blocklist=None,
    buy_yes_asset_allowlist=_SENTINEL,
) -> tuple[PaperTradingEngine, _FakeStrategy, PaperTradeStore]:
    store = PaperTradeStore(tmp_path / "paper_trades.jsonl", tmp_path / "paper_state.json")
    kwargs = dict(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,
        asset_blocklist=(),
    )
    if direction_blocklist is not None:
        kwargs["direction_blocklist"] = direction_blocklist
    if buy_yes_asset_allowlist is not _SENTINEL:
        kwargs["buy_yes_asset_allowlist"] = buy_yes_asset_allowlist
    s = _FakeStrategy(**kwargs)
    return PaperTradingEngine(store, s), s, store


def test_buy_yes_blocked_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Default strategy: BUY_YES on non-SOL asset (btc) must not fire.
    Gate is now the per-asset allowlist, not direction_blocklist."""
    caplog.set_level(logging.INFO, logger="polybot.research.paper_trading_engine")
    eng, s, store = _make_engine(tmp_path)
    # Verify default allowlist excludes btc (only SOL is allowed)
    assert "btc" not in s.buy_yes_asset_allowlist

    market = _market("dirblock-yes-0", datetime(2026, 4, 22, 0, 0, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    # Signal would otherwise pass EV filter (acc 0.70 >> fill 0.33)
    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 0, f"BUY_YES should be blocked on btc, got {len(orders)} orders"
    # Log line comes from the per-asset allowlist gate, not direction_blocklist
    assert any("BUY_YES blocked" in m and "'btc'" in m for m in caplog.messages), (
        f"expected asset-allowlist log, got: {caplog.messages!r}"
    )


def test_buy_no_still_fires_with_default_blocklist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUY_NO must still work; only BUY_YES is blocked."""
    eng, s, store = _make_engine(tmp_path)
    assert "BUY_NO" not in s.direction_blocklist

    market = _market("dirblock-no-0", datetime(2026, 4, 22, 0, 5, tzinfo=timezone.utc))
    # BUY_NO fills at 1-bid+latency. bid=0.40 → fill=0.61. acc=0.70 → EV=+0.09.
    buf = _buf(market, bid=0.40, ask=0.42)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_NO", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, f"BUY_NO should fire, got {len(orders)} orders"


def test_empty_blocklist_preserves_old_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit empty blocklist + allowlist=None = pre-shutoff behavior (BUY_YES fires)."""
    eng, s, store = _make_engine(tmp_path, direction_blocklist=frozenset(),
                                  buy_yes_asset_allowlist=None)
    assert "BUY_YES" not in s.direction_blocklist

    market = _market("dirblock-empty-0", datetime(2026, 4, 22, 0, 10, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, f"empty blocklist should allow BUY_YES, got {len(orders)} orders"


def test_default_strategy_config_direction_gates() -> None:
    """Source-code lock: after edge_pockets analysis (2026-04-22), the
    universal BUY_YES blocklist was replaced with a SOL-only allowlist.
    `direction_blocklist` is empty; `buy_yes_asset_allowlist` holds the gate."""
    s = StrategyConfig()
    # Universal direction_blocklist should be empty (per-asset gate is the
    # real gate now).
    assert s.direction_blocklist == frozenset(), (
        f"direction_blocklist should be empty post-2026-04-22; got {s.direction_blocklist}"
    )
    # BUY_YES allowed only on SOL (per edge_pockets evidence).
    assert "sol" in s.buy_yes_asset_allowlist, (
        "SOL must be in BUY_YES allowlist (+$19.80 evidence from n=66)"
    )
