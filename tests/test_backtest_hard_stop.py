"""Unit test for HARD_STOP circuit breaker in backtest_engine_v2.run_backtest.

Tests the port of paper_trading_engine.py:882-898 into the backtest.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import backtest_engine_v2 as bt  # noqa: E402


class _FakeSignal:
    def __init__(self, direction):
        self.direction = direction
        self.edge = 0.1
        self.confidence = 0.9
        self.estimated_accuracy = 0.9


class _FakeStrategy:
    def __init__(self, direction):
        self._direction = direction
        self.min_entry_price = 0.0
        self.max_entry_price = 1.0
        self.entry_time_s = 0
        self.asset_allowlist = ()
        self.asset_blocklist = ()

    def generate_signal(self, snap):
        return _FakeSignal(self._direction)


def _make_window(window_id="w1", window_start_ms=0, duration=5, resolution="UP"):
    return pd.DataFrame([{
        "window_id": window_id,
        "asset": "btc",
        "duration_minutes": duration,
        "resolution": resolution,
        "window_start_ms": window_start_ms,
        "px_open": 60000.0,
        "px_close": 60500.0,
        "poly_bid_at_entry": 0.40,
        "poly_ask_at_entry": 0.40,
    }])


def _make_fills(window_id, prices_at_times):
    return pd.DataFrame([
        {"window_id": window_id, "ts_ms": ts, "price": p, "size_shares": 10}
        for ts, p in prices_at_times
    ])


def test_hard_stop_triggers_on_buy_yes_loser():
    # BUY_YES at fp=0.40, price walks 0.40 -> 0.35 -> 0.20, then 0.70 at flatten.
    # upnl_ps at 0.20 = -0.20 <= -0.5 * 0.40 = -0.20 → HARD_STOP triggered.
    windows = _make_window(resolution="UP")
    fills = _make_fills("w1", [
        (0,      0.40),   # entry tick
        (30_000, 0.35),
        (60_000, 0.20),   # stop here
        (120_000, 0.70),  # would resolve UP if no stop
    ])
    results = bt.run_backtest(_FakeStrategy("BUY_YES"), windows, fills, fill_mode="taker")
    assert len(results) == 1
    r = results[0]
    assert r.resolution == "HARD_STOP", f"expected HARD_STOP, got {r.resolution}"
    assert r.won is False
    # pnl ≈ (−0.20 − fee) * 10, fee small
    assert -2.1 < r.pnl < -1.9, f"pnl out of range: {r.pnl}"


def test_hard_stop_does_not_trigger_on_buy_no_recovering():
    # BUY_NO at fp=0.30, YES walks 0.30 -> 0.40 -> 0.55, then resolves UP.
    # BUY_NO upnl_ps at 0.55 = (1-0.55) - 0.30 = +0.15 → no stop.
    windows = _make_window(resolution="UP")
    fills = _make_fills("w1", [
        (0,      0.30),
        (30_000, 0.40),
        (60_000, 0.55),
        (120_000, 0.60),
    ])
    results = bt.run_backtest(_FakeStrategy("BUY_NO"), windows, fills, fill_mode="taker")
    assert len(results) == 1
    r = results[0]
    assert r.resolution == "UP", f"expected UP, got {r.resolution}"
    assert r.won is False  # BUY_NO loses on UP resolution


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
