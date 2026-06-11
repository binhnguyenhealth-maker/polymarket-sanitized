"""Phase 0.3C regression test — ``scripts/phase2_per_lane_compare.compare_lane``
passes each live trade's ``secs_into_window`` through to the backtest engine
as ``entry_time_s_override``.

Previously ``compare_lane`` ran one batch backtest for the entire matched
windows_df and let the strategy default drive ``entry_time_s`` (120s). Live
trades fire at 125-145s (sometimes later). The 10-25s delta flipped signal
state for marginal trades.

This test uses a fake Strategy that records the ``entry_time_s_override``
it receives, so we can prove the override reached ``run_backtest`` for each
trade.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "phase2_per_lane_compare.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("phase2_per_lane_compare", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase2_per_lane_compare"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_per_trade_entry_s_extract():
    """Helper extracts rounded ``secs_into_window`` from a live order dict."""
    mod = _load_module()
    assert mod._per_trade_entry_s({"secs_into_window": 130.2}) == 130
    assert mod._per_trade_entry_s({"secs_into_window": 145.7}) == 146
    assert mod._per_trade_entry_s({"secs_into_window": 120}) == 120
    assert mod._per_trade_entry_s({"secs_into_window": None}) is None
    assert mod._per_trade_entry_s({}) is None
    assert mod._per_trade_entry_s({"secs_into_window": "oops"}) is None


def test_compare_lane_passes_per_trade_entry_s(tmp_path, monkeypatch):
    """Build a fake live journal with 3 resolved trades at distinct entry times
    and verify each trade's ``secs_into_window`` reaches ``run_backtest`` as
    the ``entry_time_s_override`` argument.
    """
    mod = _load_module()

    # Fake windows_df covering two slugs (three trades: two on slug-A, one on slug-B).
    windows_df = pd.DataFrame(
        [
            {
                "window_id": "btc-updown-5m-1775779200",
                "asset": "btc",
                "duration_minutes": 5,
                "window_start_ms": 1775779200 * 1000,
                "window_end_ms": (1775779200 + 300) * 1000,
                "resolution": "UP",
                "px_open": 100.0,
                "px_close": 101.0,
                "px_high": 101.5,
                "px_low": 99.5,
                "volume": 10.0,
                "ind_body_strength": 1,
                "ind_range_position": 1,
                "ind_trend_slope": 1,
                "ind_dir_efficiency": 1,
                "ind_multi_tf": 1,
            },
            {
                "window_id": "eth-updown-5m-1775779500",
                "asset": "eth",
                "duration_minutes": 5,
                "window_start_ms": 1775779500 * 1000,
                "window_end_ms": (1775779500 + 300) * 1000,
                "resolution": "DOWN",
                "px_open": 200.0,
                "px_close": 199.0,
                "px_high": 200.5,
                "px_low": 198.5,
                "volume": 5.0,
                "ind_body_strength": -1,
                "ind_range_position": -1,
                "ind_trend_slope": -1,
                "ind_dir_efficiency": -1,
                "ind_multi_tf": -1,
            },
        ]
    )
    # Fake poly fills — irrelevant to this test since we're intercepting run_backtest.
    poly_fills_df = pd.DataFrame(columns=["window_id", "ts_ms", "price", "size_usd", "side"])

    # Build live journal with 3 resolved trades
    live_jsonl = tmp_path / "live_trades_fake_lane.jsonl"
    trades = [
        {
            "event": "resolve",
            "order": {
                "order_id": "t1",
                "slug": "btc-updown-5m-1775779200",
                "direction": "BUY_YES",
                "resolution": "UP",
                "pnl": 1.23,
                "secs_into_window": 130.2,
            },
        },
        {
            "event": "resolve",
            "order": {
                "order_id": "t2",
                "slug": "btc-updown-5m-1775779200",
                "direction": "BUY_YES",
                "resolution": "UP",
                "pnl": 1.10,
                "secs_into_window": 145.9,
            },
        },
        {
            "event": "resolve",
            "order": {
                "order_id": "t3",
                "slug": "eth-updown-5m-1775779500",
                "direction": "BUY_NO",
                "resolution": "DOWN",
                "pnl": 0.80,
                "secs_into_window": 215.5,
            },
        },
    ]
    with open(live_jsonl, "w") as f:
        for t in trades:
            f.write(json.dumps(t) + "\n")

    # Capture every entry_time_s_override that run_backtest is called with.
    captured: list[dict] = []

    class _FakeTradeResult:
        def __init__(self, window_id, direction, pnl):
            self.window_id = window_id
            self.direction = direction
            self.pnl = pnl

    def fake_run_backtest(strategy, windows_df_arg, poly_fills_df_arg, **kwargs):
        captured.append(
            {
                "slugs": list(windows_df_arg["window_id"].tolist()),
                "entry_time_s_override": kwargs.get("entry_time_s_override"),
                "fill_mode": kwargs.get("fill_mode"),
            }
        )
        # Echo back a "signal" matching the single window's resolution so
        # compare_lane can count a match.
        row = windows_df_arg.iloc[0]
        direction = "BUY_YES" if row["resolution"] == "UP" else "BUY_NO"
        pnl_map = {"t1": 1.23, "t2": 1.10, "t3": 0.80}
        slug = row["window_id"]
        # Use each-trade's expected pnl based on call order
        idx = len(captured) - 1
        tk = list(pnl_map.keys())[idx] if idx < len(pnl_map) else "t1"
        return [_FakeTradeResult(slug, direction, pnl_map[tk])]

    # Register a fake lane in LANE_STRATEGY_MAP
    mod.LANE_STRATEGY_MAP["fake_lane"] = (lambda: object(), "taker")
    # Patch run_backtest
    monkeypatch.setattr(mod, "run_backtest", fake_run_backtest)

    result = mod.compare_lane(
        "fake_lane",
        live_jsonl,
        windows_df,
        poly_fills_df,
        deriv_df=None,
    )

    # Cleanup the LANE_STRATEGY_MAP entry so it doesn't leak
    del mod.LANE_STRATEGY_MAP["fake_lane"]

    assert result is not None
    # 3 live trades, 3 per-trade run_backtest calls
    assert len(captured) == 3, f"expected 3 per-trade calls, got {len(captured)}"

    # Each call's entry_time_s_override must match the live trade's rounded secs_into_window
    expected_overrides = [130, 146, 216]  # from 130.2, 145.9, 215.5 rounded
    actual_overrides = [c["entry_time_s_override"] for c in captured]
    assert actual_overrides == expected_overrides, (
        f"expected {expected_overrides}, got {actual_overrides}. "
        f"Trade-level entry_s override did NOT propagate through compare_lane."
    )

    # The single-row windows_df slice must carry only that trade's slug
    expected_slugs = [
        ["btc-updown-5m-1775779200"],
        ["btc-updown-5m-1775779200"],
        ["eth-updown-5m-1775779500"],
    ]
    actual_slugs = [c["slugs"] for c in captured]
    assert actual_slugs == expected_slugs, (
        f"expected per-trade slug isolation {expected_slugs}, got {actual_slugs}"
    )

    # All three trades should count as both_signaled (fake backtest always signals)
    assert result.both_signaled == 3, f"expected 3 both_signaled, got {result.both_signaled}"
    assert result.dir_only_match == 3, f"expected 3 direction matches, got {result.dir_only_match}"
    assert result.matches == 3, f"expected 3 full matches, got {result.matches}"
    assert result.n_live == 3
    assert result.note == "" or "missing secs_into_window" not in result.note


def test_compare_lane_handles_missing_secs_into_window(tmp_path, monkeypatch):
    """If a live trade omits ``secs_into_window``, compare_lane passes
    ``entry_time_s_override=None`` (so run_backtest uses the strategy default)
    and the resulting ``note`` field mentions the missing field count.
    """
    mod = _load_module()

    windows_df = pd.DataFrame(
        [
            {
                "window_id": "btc-updown-5m-1775779200",
                "asset": "btc",
                "duration_minutes": 5,
                "window_start_ms": 1775779200 * 1000,
                "window_end_ms": (1775779200 + 300) * 1000,
                "resolution": "UP",
                "px_open": 100.0,
                "px_close": 101.0,
                "px_high": 101.5,
                "px_low": 99.5,
                "volume": 10.0,
                "ind_body_strength": 1,
                "ind_range_position": 1,
                "ind_trend_slope": 1,
                "ind_dir_efficiency": 1,
                "ind_multi_tf": 1,
            }
        ]
    )
    poly_fills_df = pd.DataFrame(columns=["window_id", "ts_ms", "price", "size_usd", "side"])

    live_jsonl = tmp_path / "live_trades_fake_lane2.jsonl"
    # Omit secs_into_window entirely
    trades = [
        {
            "event": "resolve",
            "order": {
                "order_id": "t1",
                "slug": "btc-updown-5m-1775779200",
                "direction": "BUY_YES",
                "resolution": "UP",
                "pnl": 1.0,
                # no secs_into_window
            },
        }
    ]
    with open(live_jsonl, "w") as f:
        for t in trades:
            f.write(json.dumps(t) + "\n")

    captured_overrides = []

    class _FakeTradeResult:
        def __init__(self, window_id, direction, pnl):
            self.window_id = window_id
            self.direction = direction
            self.pnl = pnl

    def fake_run_backtest(strategy, wdf, pfdf, **kwargs):
        captured_overrides.append(kwargs.get("entry_time_s_override"))
        return [_FakeTradeResult("btc-updown-5m-1775779200", "BUY_YES", 1.0)]

    mod.LANE_STRATEGY_MAP["fake_lane2"] = (lambda: object(), "taker")
    monkeypatch.setattr(mod, "run_backtest", fake_run_backtest)

    result = mod.compare_lane("fake_lane2", live_jsonl, windows_df, poly_fills_df, deriv_df=None)
    del mod.LANE_STRATEGY_MAP["fake_lane2"]

    assert captured_overrides == [None], (
        f"trades without secs_into_window must pass entry_time_s_override=None "
        f"(strategy default), got {captured_overrides}"
    )
    assert "missing secs_into_window" in result.note
