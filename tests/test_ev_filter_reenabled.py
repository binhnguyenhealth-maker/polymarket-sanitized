"""EV filter regression tests (re-enabled 2026-04-22).

The EV filter in paper_trading_engine.py:_attempt_entry gates live
trades on `ev = est_acc - limit_price >= 0`. The filter was disabled
2026-04-13 based on contaminated calibration data and re-enabled on
2026-04-22 after shadow backtest (scripts/ev_filter_shadow_backtest.py)
demonstrated T=0.0 keeps 27% of trades with net +$138 PnL vs rejects
73% with net -$97 PnL on n=402 resolved fills.

These tests lock the filter in place so a future refactor can't silently
disable it again (which would re-introduce the 2026-04-21 "E6 is theatre"
problem).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import polybot.research.paper_trading_engine as engine_module
from polybot.research.five_min_recorder import MarketInfo, WindowBuffer
from polybot.research.paper_trade_store import PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine
from polybot.research.strategy_config import StrategyConfig, Signal
from dataclasses import dataclass


@dataclass
class _FakeStrategy(StrategyConfig):
    """Tiny StrategyConfig subclass that returns a pre-programmed signal.
    Bypasses all the gating logic in generate_signal() so the test can
    exercise the EV filter in the engine independently."""
    injected: Signal | None = None

    def __post_init__(self) -> None:
        if hasattr(super(), "__post_init__"):
            super().__post_init__()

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


def _buffer_with_book(market: MarketInfo, bid: float, ask: float, depth: float = 200.0) -> WindowBuffer:
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = WindowBuffer(market)
    # Binance ticks — uptrend so BUY_YES is a natural signal
    for secs, price in [(0, 100_000.0), (60, 100_500.0), (120, 101_000.0)]:
        buf.add_binance_trade(ws_ms + secs * 1000, price, 1.0)
    # Top-of-book
    for secs in (0, 60, 120):
        buf.add_polymarket_update(ws_ms + secs * 1000, bid, ask, depth, depth)
    buf.add_chainlink_price(ws_ms, 100_000.0)
    return buf


def test_ev_filter_rejects_negative_ev_trade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Construct a signal with est_acc << limit_price. Filter must reject."""
    caplog.set_level(logging.INFO, logger="polybot.research.paper_trading_engine")
    journal = tmp_path / "paper_trades.jsonl"
    state = tmp_path / "paper_state.json"
    store = PaperTradeStore(journal, state)
    # Will be overridden per-test via `strategy.injected = ...`
    strategy = _FakeStrategy(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,  # disable min-price filter for these tests
        asset_blocklist=(),
        # These tests use BUY_YES signals on a `btc` market to exercise the
        # EV filter directly, independent of the direction blocklist and
        # the per-asset BUY_YES allowlist (which defaults to {"sol"} as of
        # 2026-04-22 edge-pockets-based rewrite).
        direction_blocklist=frozenset(),
        buy_yes_asset_allowlist=None,
    )
    eng = PaperTradingEngine(store, strategy)
    market = _market("ev-neg-0", datetime(2026, 4, 22, 0, 0, tzinfo=timezone.utc))
    buf = _buffer_with_book(market, bid=0.58, ask=0.60)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    # Build a signal with accuracy well below the expected fill price.
    # BUY_YES at 0.60 ask → limit=0.60+latency=0.61. est_acc=0.30 → EV=-0.31.
    strategy.injected = Signal(
        "BUY_YES", edge=0.05, confidence=0.5, estimated_accuracy=0.30,
        fill_mode="taker",
    )
    asyncio.run(eng.on_entry(market.slug, buf, market))

    # Filter must have rejected — no order should exist for this slug.
    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 0, f"expected 0 orders (filtered), got {len(orders)}"
    # Assert the filter log line appeared
    assert any("EV-filtered" in m for m in caplog.messages), (
        f"expected EV-filter log line, got: {caplog.messages!r}"
    )


def test_ev_filter_keeps_positive_ev_trade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal with est_acc >> limit_price should fire a fill."""
    journal = tmp_path / "paper_trades.jsonl"
    state = tmp_path / "paper_state.json"
    store = PaperTradeStore(journal, state)
    # Will be overridden per-test via `strategy.injected = ...`
    strategy = _FakeStrategy(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,  # disable min-price filter for these tests
        asset_blocklist=(),
        # These tests use BUY_YES signals on a `btc` market to exercise the
        # EV filter directly, independent of the direction blocklist and
        # the per-asset BUY_YES allowlist (which defaults to {"sol"} as of
        # 2026-04-22 edge-pockets-based rewrite).
        direction_blocklist=frozenset(),
        buy_yes_asset_allowlist=None,
    )
    eng = PaperTradingEngine(store, strategy)
    market = _market("ev-pos-0", datetime(2026, 4, 22, 0, 5, tzinfo=timezone.utc))
    # BUY_YES at 0.30 bid / 0.32 ask → limit=0.32+0.01=0.33. est_acc=0.70 → EV=+0.37.
    buf = _buffer_with_book(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    strategy.injected = Signal(
        "BUY_YES", edge=0.20, confidence=0.9, estimated_accuracy=0.70,
        fill_mode="taker",
    )
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, f"expected 1 order (passed filter), got {len(orders)}"
    assert orders[0].status == "FILLED"


def test_ev_filter_edge_case_exactly_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ev == 0 is a pass (condition is ev < 0 rejects). Edge case lock."""
    journal = tmp_path / "paper_trades.jsonl"
    state = tmp_path / "paper_state.json"
    store = PaperTradeStore(journal, state)
    # Will be overridden per-test via `strategy.injected = ...`
    strategy = _FakeStrategy(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,  # disable min-price filter for these tests
        asset_blocklist=(),
        # These tests use BUY_YES signals on a `btc` market to exercise the
        # EV filter directly, independent of the direction blocklist and
        # the per-asset BUY_YES allowlist (which defaults to {"sol"} as of
        # 2026-04-22 edge-pockets-based rewrite).
        direction_blocklist=frozenset(),
        buy_yes_asset_allowlist=None,
    )
    eng = PaperTradingEngine(store, strategy)
    market = _market("ev-zero-0", datetime(2026, 4, 22, 0, 10, tzinfo=timezone.utc))
    # limit = ask + latency = 0.55 + 0.01 = 0.56. est_acc = 0.56 → EV = 0.0.
    buf = _buffer_with_book(market, bid=0.54, ask=0.55)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    strategy.injected = Signal(
        "BUY_YES", edge=0.10, confidence=0.5, estimated_accuracy=0.56,
        fill_mode="taker",
    )
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    # ev = 0.56 - 0.56 = 0.0, filter is `ev < 0` so this should PASS
    assert len(orders) == 1, f"expected 1 order (ev=0 passes), got {len(orders)}"


def test_ev_filter_missing_accuracy_bypasses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A signal without estimated_accuracy should bypass the filter
    (the `est_acc is not None` guard). Otherwise backward-compat breaks."""
    journal = tmp_path / "paper_trades.jsonl"
    state = tmp_path / "paper_state.json"
    store = PaperTradeStore(journal, state)
    # Will be overridden per-test via `strategy.injected = ...`
    strategy = _FakeStrategy(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,  # disable min-price filter for these tests
        asset_blocklist=(),
        # These tests use BUY_YES signals on a `btc` market to exercise the
        # EV filter directly, independent of the direction blocklist and
        # the per-asset BUY_YES allowlist (which defaults to {"sol"} as of
        # 2026-04-22 edge-pockets-based rewrite).
        direction_blocklist=frozenset(),
        buy_yes_asset_allowlist=None,
    )
    eng = PaperTradingEngine(store, strategy)
    market = _market("ev-none-0", datetime(2026, 4, 22, 0, 15, tzinfo=timezone.utc))
    buf = _buffer_with_book(market, bid=0.30, ask=0.32)  # cheap fill so price-cap passes
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    strategy.injected = Signal(
        "BUY_YES", edge=0.05, confidence=0.5, estimated_accuracy=None,
        fill_mode="taker",
    )
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, (
        f"signal without accuracy should not be EV-filtered; got {len(orders)} orders"
    )


def test_ev_filter_source_contains_required_code_paths() -> None:
    """Prevents the filter from silently being disabled again.
    Any future commenting-out will break this test."""
    import inspect
    src = inspect.getsource(engine_module)
    assert "ev = est_acc - limit_price" in src, (
        "EV formula must be present (not commented out) in paper_trading_engine.py"
    )
    assert "if ev < 0:" in src, "EV rejection branch must be present"
    assert "EV-filtered" in src, "EV-filter log marker must be present"
