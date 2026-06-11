"""BUY_YES asset-allowlist gate tests (evidence-based 2026-04-22).

Per results/edge_pockets_2026-04-22.md on T1-clean n=640:
  sol|BUY_YES: WR 66.7% [54.7%, 76.8%], pps +$0.089, +$19.80 total (n=66)
  non-SOL BUY_YES: negative in every asset

Universal BUY_YES blocklist (shipped in b1bf3de) was over-restrictive.
Replaced with per-asset allowlist, default {"sol"}.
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


def _market(slug: str, asset: str, window_start: datetime) -> MarketInfo:
    return MarketInfo(
        market_id=f"m-{slug}",
        condition_id=f"c-{slug}",
        slug=slug,
        yes_token_id=f"y-{slug}",
        no_token_id=f"n-{slug}",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=5),
        asset=asset,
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


def _make_engine(tmp_path: Path, **strategy_kwargs):
    store = PaperTradeStore(tmp_path / "j.jsonl", tmp_path / "s.json")
    base = dict(
        spread_exploration=(),
        use_t_distribution=False,
        entry_time_s=60,
        max_market_spread_c=5.0,
        max_entry_price=0.99,
        max_entry_price_yes=0.99,
        min_entry_price=0.0,
        asset_blocklist=(),
    )
    base.update(strategy_kwargs)
    s = _FakeStrategy(**base)
    return PaperTradingEngine(store, s), s, store


def test_default_allowlist_is_sol_only() -> None:
    s = StrategyConfig()
    assert s.buy_yes_asset_allowlist == frozenset({"sol"}), (
        f"default allowlist should be SOL-only, got {s.buy_yes_asset_allowlist}"
    )
    assert s.direction_blocklist == frozenset(), (
        "default direction_blocklist should now be empty (per-asset gate "
        f"supersedes), got {s.direction_blocklist}"
    )


def test_buy_yes_blocked_on_btc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """BUY_YES on BTC (not in allowlist) must be rejected."""
    caplog.set_level(logging.INFO, logger="polybot.research.paper_trading_engine")
    eng, s, store = _make_engine(tmp_path)
    market = _market("btc-updown-5m-xxx", "btc", datetime(2026, 4, 22, 6, 0, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 0, f"BTC BUY_YES should be blocked, got {len(orders)}"
    assert any("BUY_YES blocked" in m and "'btc'" in m for m in caplog.messages), (
        f"expected asset-allowlist log, got: {caplog.messages!r}"
    )


def test_buy_yes_allowed_on_sol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUY_YES on SOL (in allowlist) must PASS the gate (still subject to EV
    filter and other gates, but not direction-blocked)."""
    eng, s, store = _make_engine(tmp_path)
    market = _market("sol-updown-5m-xxx", "sol", datetime(2026, 4, 22, 6, 5, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)  # cheap fill → EV passes
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, f"SOL BUY_YES should fire, got {len(orders)}"


def test_buy_no_never_blocked_by_this_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUY_NO is never touched by the BUY_YES allowlist, regardless of asset."""
    eng, s, store = _make_engine(tmp_path)
    for asset in ("btc", "eth", "sol", "xrp", "doge", "bnb"):
        market = _market(f"{asset}-updown-5m-xxx", asset,
                         datetime(2026, 4, 22, 6, 10 + hash(asset) % 30, tzinfo=timezone.utc))
        # BUY_NO fills at 1-bid. bid=0.40 → fill=0.61. est_acc=0.70 → EV=+0.09 (passes).
        buf = _buf(market, bid=0.40, ask=0.42)
        clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
        monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

        s.injected = Signal("BUY_NO", edge=0.10, confidence=0.9,
                            estimated_accuracy=0.70, fill_mode="taker")
        asyncio.run(eng.on_entry(market.slug, buf, market))

        orders = store.get_orders_for_slug(market.slug)
        assert len(orders) == 1, (
            f"BUY_NO on {asset} should fire regardless of allowlist; got {len(orders)}"
        )


def test_empty_allowlist_blocks_all_buy_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit empty allowlist = universal block (opt-in to old behavior)."""
    eng, s, store = _make_engine(tmp_path, buy_yes_asset_allowlist=frozenset())
    market = _market("sol-updown-5m-xxx", "sol",
                     datetime(2026, 4, 22, 6, 20, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 0, (
        f"empty allowlist should block all BUY_YES; got {len(orders)}"
    )


def test_none_allowlist_disables_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing allowlist=None disables the gate entirely (backward compat)."""
    eng, s, store = _make_engine(tmp_path, buy_yes_asset_allowlist=None)
    market = _market("btc-updown-5m-xxx", "btc",
                     datetime(2026, 4, 22, 6, 30, tzinfo=timezone.utc))
    buf = _buf(market, bid=0.30, ask=0.32)
    clock_ms = int(market.window_start.timestamp() * 1000) + 125_000
    monkeypatch.setattr(engine_module, "_ms_now", lambda: clock_ms)

    s.injected = Signal("BUY_YES", edge=0.10, confidence=0.9,
                        estimated_accuracy=0.70, fill_mode="taker")
    asyncio.run(eng.on_entry(market.slug, buf, market))

    orders = store.get_orders_for_slug(market.slug)
    assert len(orders) == 1, (
        f"None allowlist should disable gate; BTC BUY_YES should fire, got {len(orders)}"
    )
