"""Tests for orderflow feature computation in strategy_sim."""
from __future__ import annotations
from datetime import datetime, timezone
import pytest
from polybot.research.strategy_sim import build_decision_snapshot


def _obs_with_orderflow(*, ticks, entry_time_s=120):
    ws = datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)
    binance_prices = []
    for offset_ms, price, qty, is_buyer_maker in ticks:
        binance_prices.append([ws_ms + offset_ms, price, 1 if is_buyer_maker else 0])
    return {
        "window_start": ws.isoformat(),
        "asset": "btc",
        "duration_minutes": 5,
        "binance_prices": binance_prices,
        "polymarket_best_bid": [[ws_ms + 100_000, 0.48]],
        "polymarket_best_ask": [[ws_ms + 100_000, 0.52]],
        "polymarket_bid_depth": [],
        "polymarket_ask_depth": [],
        "chainlink_prices": [],
    }


def test_orderflow_buy_dominated():
    ticks = [(0, 100.0, 0.1, False), (5000, 100.1, 0.2, False), (10000, 100.2, 0.15, False), (15000, 100.3, 0.1, False)]
    snap = build_decision_snapshot(_obs_with_orderflow(ticks=ticks), entry_time_s=120)
    assert snap is not None
    assert snap.taker_buy_vol is not None and snap.taker_buy_vol > 0.0
    assert snap.taker_sell_vol == pytest.approx(0.0)


def test_orderflow_sell_dominated():
    ticks = [(0, 100.0, 0.1, True), (5000, 99.9, 0.2, True), (10000, 99.8, 0.15, True), (15000, 99.7, 0.1, True)]
    snap = build_decision_snapshot(_obs_with_orderflow(ticks=ticks), entry_time_s=120)
    assert snap is not None
    assert snap.taker_sell_vol is not None and snap.taker_sell_vol > 0.0
    assert snap.taker_buy_vol == pytest.approx(0.0)


def test_orderflow_mixed():
    ticks = [(0, 100.0, 1.0, False), (5000, 100.1, 1.0, True), (10000, 100.2, 2.0, False), (15000, 100.0, 0.5, True)]
    snap = build_decision_snapshot(_obs_with_orderflow(ticks=ticks), entry_time_s=120)
    assert snap is not None
    assert snap.taker_buy_vol == pytest.approx(100.0 + 100.2, rel=0.01)
    assert snap.taker_sell_vol == pytest.approx(100.1 + 100.0, rel=0.01)


def test_orderflow_legacy_2_element_ticks():
    ws = datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)
    obs = {
        "window_start": ws.isoformat(), "asset": "btc", "duration_minutes": 5,
        "binance_prices": [[ws_ms, 100.0], [ws_ms + 5000, 100.1], [ws_ms + 10000, 100.2], [ws_ms + 15000, 100.3]],
        "polymarket_best_bid": [[ws_ms + 100_000, 0.48]], "polymarket_best_ask": [[ws_ms + 100_000, 0.52]],
        "polymarket_bid_depth": [], "polymarket_ask_depth": [], "chainlink_prices": [],
    }
    snap = build_decision_snapshot(obs, entry_time_s=120)
    assert snap is not None
    assert snap.taker_buy_vol is None
    assert snap.taker_sell_vol is None


def test_orderflow_only_uses_ticks_before_entry():
    # Need >=3 ticks before entry (120s = 120000ms) for snapshot to be built
    ticks = [
        (0, 100.0, 1.0, False),       # buy taker, before entry
        (30000, 100.05, 1.0, False),   # buy taker, before entry
        (60000, 100.1, 1.0, True),     # sell taker, before entry
        (130000, 100.2, 100.0, False), # buy taker, AFTER entry — must be excluded
    ]
    snap = build_decision_snapshot(_obs_with_orderflow(ticks=ticks), entry_time_s=120)
    assert snap is not None
    assert snap.taker_buy_vol == pytest.approx(100.0 + 100.05, rel=0.01)
    assert snap.taker_sell_vol == pytest.approx(100.1, rel=0.01)


def test_window_buffer_stores_is_buyer_maker() -> None:
    """WindowBuffer.add_binance_trade should store is_buyer_maker in tick data."""
    from datetime import datetime, timezone
    from polybot.research.five_min_recorder import MarketInfo, WindowBuffer

    market = MarketInfo(
        market_id="test",
        condition_id="test",
        slug="btc-updown-5m-test",
        yes_token_id="yes",
        no_token_id="no",
        window_start=datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 4, 10, 0, 5, tzinfo=timezone.utc),
        asset="btc",
        duration_minutes=5,
    )
    buf = WindowBuffer(market)
    buf.add_binance_trade(1000, 100.0, 0.5, is_buyer_maker=True)
    buf.add_binance_trade(2000, 100.1, 0.3, is_buyer_maker=False)
    buf.add_binance_trade(3000, 100.2, 0.2)  # legacy call without is_buyer_maker

    assert len(buf.binance_trades) == 3
    assert len(buf.binance_trades[0]) == 3  # [ts, price, 1]
    assert buf.binance_trades[0][2] == 1    # True → 1
    assert len(buf.binance_trades[1]) == 3  # [ts, price, 0]
    assert buf.binance_trades[1][2] == 0    # False → 0
    assert len(buf.binance_trades[2]) == 2  # legacy format [ts, price]
