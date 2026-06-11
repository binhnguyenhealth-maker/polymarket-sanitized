"""T5 regression test — live path must synthesize book_* from top-of-book.

Per Codex `results/codex_T5_backtest_live_equivalence_2026-04-21.md`
and fix in `src/polybot/research/strategy_sim.py`.

Before the fix, `build_snapshot_from_buffer` left all eight `book_*`
DecisionSnapshot fields None when the full live orderbook ladder
(`buf.live_book_bids` / `buf.live_book_asks`) was absent or stale,
while `build_decision_snapshot` on the same observation synthesized
the fields from top-of-book. The asymmetry caused
`CandleSniperConfig._voter_book_imbalance` to emit a silent 0.0 in
live but a real value in backtest.

After the fix, when the full ladder is missing, the live path falls
back to top-of-book synthesis via the shared
`_book_fields_from_top_of_book` helper. The backtest path was already
using this logic inline and now routes through the same helper, so
both paths must agree on these fields when only top-of-book is
available.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from polybot.research.five_min_recorder import MarketInfo, WindowBuffer
from polybot.research.strategy_sim import (
    _book_fields_from_top_of_book,
    build_decision_snapshot,
    build_snapshot_from_buffer,
)


def _make_market(
    slug: str = "btc-updown-5m-0",
    window_start: datetime | None = None,
    duration_minutes: int = 5,
) -> MarketInfo:
    if window_start is None:
        window_start = datetime(2026, 4, 21, 0, 0, 0, tzinfo=timezone.utc)
    return MarketInfo(
        market_id="m1",
        condition_id="c1",
        slug=slug,
        yes_token_id="t_yes",
        no_token_id="t_no",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=duration_minutes),
        asset="btc",
        duration_minutes=duration_minutes,
        resolution_source="binance",
    )


def _populate_buffer(buf: WindowBuffer, market: MarketInfo) -> int:
    """Populate a buffer with top-of-book + ticks, NO live ladder."""
    ws_ms = int(market.window_start.timestamp() * 1000)
    # Binance ticks covering 0-120s for entry_time_s=120
    for secs, price in [
        (0, 100_000.0),
        (10, 100_020.0),
        (30, 100_080.0),
        (60, 100_200.0),
        (90, 100_350.0),
        (120, 100_500.0),
    ]:
        buf.add_binance_trade(ws_ms + secs * 1000, price, 1.0)
    # Top-of-book updates (bid, ask, bid_depth, ask_depth)
    for secs, bid, ask, bid_depth, ask_depth in [
        (0, 0.40, 0.44, 110.0, 112.0),
        (60, 0.48, 0.52, 140.0, 100.0),
        (120, 0.52, 0.54, 150.0, 90.0),
    ]:
        buf.add_polymarket_update(ws_ms + secs * 1000, bid, ask, bid_depth, ask_depth)
    buf.add_chainlink_price(ws_ms, 100_000.0)
    return ws_ms


def _obs_from_buffer_state(market: MarketInfo, ws_ms: int) -> dict:
    """Build a minimal observation dict mirroring the buffer state for the
    backtest-path build_decision_snapshot."""
    return {
        "asset": market.asset,
        "duration_minutes": market.duration_minutes,
        "window_start": market.window_start.isoformat(),
        "binance_prices": [
            [ws_ms + 0 * 1000, 100_000.0],
            [ws_ms + 10 * 1000, 100_020.0],
            [ws_ms + 30 * 1000, 100_080.0],
            [ws_ms + 60 * 1000, 100_200.0],
            [ws_ms + 90 * 1000, 100_350.0],
            [ws_ms + 120 * 1000, 100_500.0],
        ],
        "polymarket_best_bid": [
            [ws_ms + 0 * 1000, 0.40],
            [ws_ms + 60 * 1000, 0.48],
            [ws_ms + 120 * 1000, 0.52],
        ],
        "polymarket_best_ask": [
            [ws_ms + 0 * 1000, 0.44],
            [ws_ms + 60 * 1000, 0.52],
            [ws_ms + 120 * 1000, 0.54],
        ],
        "polymarket_bid_depth": [
            [ws_ms + 0 * 1000, 110.0],
            [ws_ms + 60 * 1000, 140.0],
            [ws_ms + 120 * 1000, 150.0],
        ],
        "polymarket_ask_depth": [
            [ws_ms + 0 * 1000, 112.0],
            [ws_ms + 60 * 1000, 100.0],
            [ws_ms + 120 * 1000, 90.0],
        ],
        "chainlink_prices": [[ws_ms, 100_000.0]],
    }


# ---------------------------------------------------------------------------
# Helper behavior
# ---------------------------------------------------------------------------


def test_helper_returns_none_dict_when_inputs_missing() -> None:
    # Any None input → all book_* return None except weighted_mid (=poly_mid)
    out = _book_fields_from_top_of_book(None, 0.5, 100.0, 100.0, 0.49)
    assert out["book_bid_value"] is None
    assert out["book_ask_value"] is None
    assert out["book_imbalance_ratio"] is None
    assert out["book_n_bid_levels"] is None
    assert out["book_n_ask_levels"] is None
    assert out["book_whale_bid"] is None
    assert out["book_whale_ask"] is None
    assert out["book_weighted_mid"] == 0.49


def test_helper_computes_expected_values() -> None:
    out = _book_fields_from_top_of_book(
        poly_bid=0.50,
        poly_ask=0.54,
        bid_depth=100.0,
        ask_depth=50.0,
        poly_mid=0.52,
    )
    # 0.50 * 100 = 50.0
    # 0.54 * 50  = 27.0
    assert out["book_bid_value"] == 50.0
    assert out["book_ask_value"] == 27.0
    # imbalance = (50 - 27) / (50 + 27) = 23 / 77 = 0.2987...
    assert out["book_imbalance_ratio"] == 0.2987
    assert out["book_n_bid_levels"] == 1
    assert out["book_n_ask_levels"] == 1
    assert out["book_whale_bid"] == 100.0
    assert out["book_whale_ask"] == 50.0
    assert out["book_weighted_mid"] == 0.52


def test_helper_imbalance_none_when_total_zero() -> None:
    # Both sides zero depth → zero total → ratio stays None
    out = _book_fields_from_top_of_book(0.5, 0.5, 0.0, 0.0, 0.5)
    assert out["book_bid_value"] == 0.0
    assert out["book_ask_value"] == 0.0
    assert out["book_imbalance_ratio"] is None


# ---------------------------------------------------------------------------
# Backtest ↔ live parity when only top-of-book is available
# ---------------------------------------------------------------------------


def test_live_path_populates_book_fields_without_ladder() -> None:
    """Before fix: all 8 book_* fields were None when ladder missing.
    After fix: they match the top-of-book synthesis."""
    market = _make_market()
    buf = WindowBuffer(market)
    _populate_buffer(buf, market)
    # NO live_book_bids / live_book_asks → forces the fallback path

    snap = build_snapshot_from_buffer(buf, market, entry_time_s=120)
    assert snap is not None

    # These must no longer be None (T5 fix)
    assert snap.book_bid_value is not None
    assert snap.book_ask_value is not None
    assert snap.book_imbalance_ratio is not None
    assert snap.book_weighted_mid is not None
    assert snap.book_n_bid_levels == 1
    assert snap.book_n_ask_levels == 1
    assert snap.book_whale_bid is not None
    assert snap.book_whale_ask is not None


def test_live_and_backtest_agree_on_book_fields() -> None:
    """Both paths must produce equal book_* fields for the same observation
    when only top-of-book is present."""
    market = _make_market()
    buf = WindowBuffer(market)
    ws_ms = _populate_buffer(buf, market)
    obs = _obs_from_buffer_state(market, ws_ms)

    live_snap = build_snapshot_from_buffer(buf, market, entry_time_s=120)
    bt_snap = build_decision_snapshot(obs, entry_time_s=120)

    assert live_snap is not None
    assert bt_snap is not None

    for field in (
        "book_bid_value",
        "book_ask_value",
        "book_imbalance_ratio",
        "book_weighted_mid",
        "book_n_bid_levels",
        "book_n_ask_levels",
        "book_whale_bid",
        "book_whale_ask",
    ):
        live_val = getattr(live_snap, field)
        bt_val = getattr(bt_snap, field)
        assert live_val == bt_val, (
            f"{field} diverges: live={live_val} vs backtest={bt_val}"
        )


def test_live_and_backtest_agree_across_entry_times() -> None:
    """Equivalence must hold at 30s, 45s, 120s — the entry times Codex
    tested in the equivalence audit."""
    market = _make_market()
    buf = WindowBuffer(market)
    ws_ms = _populate_buffer(buf, market)
    obs = _obs_from_buffer_state(market, ws_ms)

    for entry_time_s in (30, 45, 120):
        live_snap = build_snapshot_from_buffer(buf, market, entry_time_s=entry_time_s)
        bt_snap = build_decision_snapshot(obs, entry_time_s=entry_time_s)
        assert live_snap is not None, f"live None at {entry_time_s}s"
        assert bt_snap is not None, f"backtest None at {entry_time_s}s"
        assert (
            live_snap.book_imbalance_ratio == bt_snap.book_imbalance_ratio
        ), (
            f"book_imbalance_ratio diverges at {entry_time_s}s: "
            f"live={live_snap.book_imbalance_ratio} "
            f"backtest={bt_snap.book_imbalance_ratio}"
        )
