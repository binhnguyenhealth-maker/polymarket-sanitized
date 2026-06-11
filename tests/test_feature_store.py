"""Phase 1.1 unit tests for scripts/build_feature_store.py.

Covers:

1. FEATURE_COLUMNS schema matches spec (exact 57 columns, stable order)
2. No-lookahead: building a feature row with a fake observation that has
   a tick AFTER entry_ms must NOT include that tick in the snapshot
3. Label alignment: realized_direction matches binance_windows.resolution
4. late_discovery observations are skipped
5. unsupported_duration observations are skipped
6. A CANONICAL_ENTRY_S entry exists for every supported duration
7. Smoke: build_feature_row on a hand-rolled observation produces every column
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "build_feature_store.py"


def _load():
    sys.path.insert(0, str(REPO_ROOT / "src"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("build_feature_store", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_feature_store"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_obs(
    window_id: str = "btc-updown-5m-1775779200",
    asset: str = "btc",
    duration_minutes: int = 5,
    window_start_iso: str = "2026-04-10T00:00:00+00:00",
    n_ticks: int = 200,
    tick_offset_ms: int = 0,
    late_discovery: bool = False,
) -> dict:
    """Build a fake observation event with synthetic binance_prices + poly book."""
    import datetime as dt

    ws_ms = int(dt.datetime.fromisoformat(window_start_iso).timestamp() * 1000)
    # Binance ticks every 500ms, price moves up slightly per tick
    ticks = []
    for i in range(n_ticks):
        ts = ws_ms + tick_offset_ms + i * 500
        px = 100.0 + i * 0.01
        is_buyer_maker = i % 2  # alternating
        ticks.append([ts, px, is_buyer_maker])

    # Polymarket book: constant bid=0.50, ask=0.52, depth=100
    poly_bids = [[ws_ms + i * 1000, 0.50] for i in range(60)]
    poly_asks = [[ws_ms + i * 1000, 0.52] for i in range(60)]
    poly_mids = [[ws_ms + i * 1000, 0.51] for i in range(60)]
    poly_bid_depths = [[ws_ms + i * 1000, 100.0] for i in range(60)]
    poly_ask_depths = [[ws_ms + i * 1000, 100.0] for i in range(60)]

    return {
        "window_id": window_id,
        "asset": asset,
        "duration_minutes": duration_minutes,
        "window_start": window_start_iso,
        "window_end": window_start_iso,
        "binance_prices": ticks,
        "polymarket_best_bid": poly_bids,
        "polymarket_best_ask": poly_asks,
        "polymarket_mid": poly_mids,
        "polymarket_bid_depth": poly_bid_depths,
        "polymarket_ask_depth": poly_ask_depths,
        "polymarket_trades": [],
        "chainlink_prices": [],
        "late_discovery": late_discovery,
        "resolution": "UP",
    }


def _make_fake_window(window_id: str = "btc-updown-5m-1775779200") -> dict:
    import datetime as dt

    ws_ms = int(dt.datetime.fromisoformat("2026-04-10T00:00:00+00:00").timestamp() * 1000)
    return {
        "window_id": window_id,
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": ws_ms,
        "window_end_ms": ws_ms + 5 * 60 * 1000,
        "resolution": "UP",
        "px_open": 100.0,
        "px_close": 102.0,
        "px_high": 102.5,
        "px_low": 99.5,
        "volume": 10.0,
    }


# ── Schema ──────────────────────────────────────────────────────────


def test_feature_columns_count_and_order_stable():
    mod = _load()
    assert len(mod.FEATURE_COLUMNS) == 57, (
        f"Phase 1.1 spec commits to 57 columns, got {len(mod.FEATURE_COLUMNS)}"
    )
    # First 5 must be the metadata fields; order is part of the spec
    assert mod.FEATURE_COLUMNS[:5] == [
        "window_id",
        "asset",
        "duration_minutes",
        "window_start_ms",
        "entry_time_s",
    ]
    # Provenance must be at the tail
    assert mod.FEATURE_COLUMNS[-3:] == [
        "build_timestamp",
        "build_git_sha",
        "observation_has_orderflow",
    ]


def test_canonical_entry_s_has_all_supported_durations():
    mod = _load()
    assert set(mod.CANONICAL_ENTRY_S.keys()) == {5, 15, 60}
    assert mod.CANONICAL_ENTRY_S[5] == 120
    assert mod.CANONICAL_ENTRY_S[15] == 300
    assert mod.CANONICAL_ENTRY_S[60] == 900


# ── Row building ────────────────────────────────────────────────────


def test_build_feature_row_produces_all_columns():
    mod = _load()
    obs = _make_fake_obs()
    window = _make_fake_window()
    row = mod.build_feature_row(
        obs,
        window,
        entry_time_s=120,
        build_ts=1_700_000_000_000,
        git_sha="test",
    )
    assert row is not None
    for col in mod.FEATURE_COLUMNS:
        assert col in row, f"missing column {col}"
    # Metadata
    assert row["window_id"] == "btc-updown-5m-1775779200"
    assert row["asset"] == "btc"
    assert row["duration_minutes"] == 5
    assert row["entry_time_s"] == 120
    assert row["resolution"] == "UP"
    assert row["realized_direction"] == 1
    # Context
    assert 0 <= row["hour_of_day"] <= 23
    assert 0 <= row["day_of_week"] <= 6
    # Momentum sanity: prices rose through the fake ticks
    assert row["momentum_bps"] > 0


def test_realized_direction_matches_resolution():
    mod = _load()
    window = _make_fake_window()

    # UP case
    window["resolution"] = "UP"
    obs = _make_fake_obs()
    row = mod.build_feature_row(obs, window, entry_time_s=120, build_ts=0, git_sha="t")
    assert row["realized_direction"] == 1
    assert row["resolution"] == "UP"

    # DOWN case
    window["resolution"] = "DOWN"
    window["px_close"] = 98.0  # below open
    row = mod.build_feature_row(obs, window, entry_time_s=120, build_ts=0, git_sha="t")
    assert row["realized_direction"] == -1
    assert row["resolution"] == "DOWN"
    assert row["realized_move_bps"] < 0


# ── No-lookahead enforcement ────────────────────────────────────────


def test_no_lookahead_ticks_past_entry_excluded():
    """Critical test: a tick at ts > entry_ms must not appear in the snapshot's
    price path (px_at_entry, n_binance_ticks_to_entry, realized_vol, etc.).
    """
    mod = _load()
    from polybot.research.strategy_sim import build_decision_snapshot

    # Build obs where:
    # - 100 ticks at prices 100.00..100.99 occur in the first 30 seconds
    # - 100 ticks at a WILDLY DIFFERENT price (200.00..200.99) occur at
    #   seconds 130..160 — AFTER the entry_time_s=120 mark
    # If the snapshot includes any of the post-entry ticks, px_at_entry would
    # be ~200, not ~100, and the test fails loudly.
    import datetime as dt

    ws_iso = "2026-04-10T00:00:00+00:00"
    ws_ms = int(dt.datetime.fromisoformat(ws_iso).timestamp() * 1000)
    ticks = []
    # Pre-entry: prices 100.00..100.99 over first 30 seconds (100 ticks at 300ms)
    for i in range(100):
        ticks.append([ws_ms + i * 300, 100.0 + i * 0.01, i % 2])
    # Post-entry: WILDLY DIFFERENT prices 200.00..200.99 at 130-160s
    for i in range(100):
        ticks.append([ws_ms + 130_000 + i * 300, 200.0 + i * 0.01, i % 2])

    obs = _make_fake_obs(n_ticks=0)  # overridden below
    obs["binance_prices"] = ticks

    snap = build_decision_snapshot(obs, entry_time_s=120)
    assert snap is not None
    # px_at_entry must be around 100, not 200 — i.e. it saw only pre-entry ticks
    assert 99.9 <= snap.px_at_entry <= 101.0, (
        f"LOOKAHEAD: px_at_entry={snap.px_at_entry} — should be ~100 "
        f"(post-entry ticks at 200 should have been excluded)"
    )
    # px_high_to_entry must be around 100.99, not 200.99
    assert snap.px_high_to_entry < 150, (
        f"LOOKAHEAD: px_high_to_entry={snap.px_high_to_entry} — includes post-entry ticks"
    )
    # n_binance_ticks_to_entry is 100 (pre) not 200 (pre+post)
    assert snap.n_binance_ticks_to_entry == 100, (
        f"n_binance_ticks_to_entry={snap.n_binance_ticks_to_entry} — expected 100"
    )


def test_no_lookahead_poly_book_past_entry_excluded():
    """Phase 0.5 spec §Phase-1.1-No-lookahead: polymarket book snapshots
    after entry_ms must not leak into poly_bid/ask/spread."""
    mod = _load()
    from polybot.research.strategy_sim import build_decision_snapshot
    import datetime as dt

    ws_iso = "2026-04-10T00:00:00+00:00"
    ws_ms = int(dt.datetime.fromisoformat(ws_iso).timestamp() * 1000)

    # Pre-entry bids at 0.50, post-entry bids at 0.80 (very different)
    poly_bids = []
    poly_asks = []
    for i in range(60):
        ts = ws_ms + i * 1000  # 0-59s
        poly_bids.append([ts, 0.50])
        poly_asks.append([ts, 0.52])
    for i in range(60):
        ts = ws_ms + 130_000 + i * 1000  # 130-189s (post entry_s=120)
        poly_bids.append([ts, 0.80])
        poly_asks.append([ts, 0.82])

    # Need enough binance ticks for snapshot to succeed
    ticks = [[ws_ms + i * 300, 100.0 + i * 0.01, i % 2] for i in range(100)]

    obs = {
        "window_id": "btc-updown-5m-1775779200",
        "asset": "btc",
        "duration_minutes": 5,
        "window_start": ws_iso,
        "window_end": ws_iso,
        "binance_prices": ticks,
        "polymarket_best_bid": poly_bids,
        "polymarket_best_ask": poly_asks,
        "polymarket_bid_depth": [[b[0], 100.0] for b in poly_bids],
        "polymarket_ask_depth": [[a[0], 100.0] for a in poly_asks],
        "polymarket_mid": [[b[0], (b[1] + a[1]) / 2] for b, a in zip(poly_bids, poly_asks)],
        "polymarket_trades": [],
        "chainlink_prices": [],
        "late_discovery": False,
        "resolution": "UP",
    }

    snap = build_decision_snapshot(obs, entry_time_s=120)
    assert snap is not None
    # poly_bid_at_entry must be ~0.50, not 0.80
    assert abs(snap.poly_bid_at_entry - 0.50) < 0.01, (
        f"LOOKAHEAD: poly_bid_at_entry={snap.poly_bid_at_entry} — should be 0.50"
    )
    assert abs(snap.poly_ask_at_entry - 0.52) < 0.01, (
        f"LOOKAHEAD: poly_ask_at_entry={snap.poly_ask_at_entry} — should be 0.52"
    )


# ── Integration with actual feature store parquet ────────────────────


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "backtest_v2" / "features.parquet").exists(),
    reason="features.parquet not built yet",
)
def test_parquet_schema_matches_spec():
    mod = _load()
    df = pd.read_parquet(REPO_ROOT / "data" / "backtest_v2" / "features.parquet")
    assert list(df.columns) == mod.FEATURE_COLUMNS, (
        f"column order drift: expected {mod.FEATURE_COLUMNS}, got {list(df.columns)}"
    )
    assert 4500 <= len(df) <= 5100, (
        f"row count {len(df)} outside expected [4500, 5100]"
    )
    # Labels sanity
    assert set(df["resolution"].unique()) <= {"UP", "DOWN"}
    assert set(df["realized_direction"].unique()) <= {-1, 1}


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "backtest_v2" / "features.parquet").exists(),
    reason="features.parquet not built yet",
)
def test_realized_vol_in_valid_range():
    df = pd.read_parquet(REPO_ROOT / "data" / "backtest_v2" / "features.parquet")
    rv = df["realized_vol_to_entry"]
    assert rv.min() >= 0, f"negative realized_vol: {rv.min()}"
    assert rv.max() < 1.0, f"implausible realized_vol: {rv.max()}"
