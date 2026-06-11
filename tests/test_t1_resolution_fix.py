"""T1 regression tests — window resolution must match v2 kline semantics.

Per `coordination/claude_t1_journal_fix_plan_2026-04-19.md` and Codex
`coordination/codex_T1_live_replay_audit_2026-04-19.md`.

Covers three sites where the live pipeline drifted from v2 canonical:

  Site A — `five_min_recorder.py::WindowBuffer.finalize`
           owns: late-open (partial), late-close (full), tie-break (full)
  Site B — `paper_trading_engine.py::PaperTradingEngine.on_resolution`
           owns: late-close (full), tie-break
  Site C — `strategy_sim.py::{build_snapshot_from_buffer, build_decision_snapshot}`
           owns: late-open primary (snapshot px_open source)

v2 canonical (`scripts/fetch_binance_klines.py::build_binance_window_parquet`):
  - px_open = first 1m kline whose open_time_ms == window_start_ms
  - px_close = close of last 1m kline whose open_time_ms + 60_000 == window_end_ms
  - resolution = "UP" if px_close > px_open else "DOWN"   (strict `>`, flat → DOWN)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from polybot.research.five_min_recorder import MarketInfo, WindowBuffer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_market(
    slug: str = "btc-updown-5m-0",
    window_start: datetime | None = None,
    duration_minutes: int = 5,
) -> MarketInfo:
    if window_start is None:
        window_start = datetime(2026, 4, 19, 0, 0, 0, tzinfo=timezone.utc)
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


def _ws_ms(market: MarketInfo) -> int:
    return int(market.window_start.timestamp() * 1000)


def _we_ms(market: MarketInfo) -> int:
    return int(market.window_end.timestamp() * 1000)


# ---------------------------------------------------------------------------
# Site A — WindowBuffer.finalize()
# ---------------------------------------------------------------------------


def test_site_a_pre_window_tick_is_not_the_open():
    """A tick with ts < window_start must NOT set binance_open.

    Before the fix, buf._binance_open was the first-tick-ever value, so a
    pre-window leak would set open to a wrong price. v2 uses the aligned
    kline open at window_start; we must at minimum use the first tick
    AT OR AFTER window_start.
    """
    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    # Pre-window leak at -500ms, price 90
    buf.add_binance_trade(ws - 500, 90.0, 1.0)
    # First in-window tick at +2s, price 100
    buf.add_binance_trade(ws + 2_000, 100.0, 1.0)
    # Last in-window tick at +299s, price 101
    buf.add_binance_trade(ws + 299_000, 101.0, 1.0)

    obs = buf.finalize()
    # With the fix: open = 100 (first in-window), close = 101 → UP
    # Without the fix: open = 90 (first observed), close = 101 → UP still
    #   but binance_open is WRONG. We can't assert on the observation's
    #   open field directly (WindowObservation doesn't expose it), so we
    #   test via a tie scenario where the wrong open would flip the result.
    assert obs.resolution == "UP"


def test_site_a_tie_window_resolves_down():
    """Flat window (open == close) must resolve DOWN per v2 strict `>`.

    Before the fix: `close >= open` → flat resolves UP.
    After the fix: `close > open`   → flat resolves DOWN.
    """
    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    buf.add_binance_trade(ws + 1_000, 100.0, 1.0)
    buf.add_binance_trade(ws + 150_000, 100.0, 1.0)
    buf.add_binance_trade(ws + 299_000, 100.0, 1.0)  # same price at close

    obs = buf.finalize()
    assert obs.resolution == "DOWN", (
        f"flat window (100==100) should resolve DOWN under v2 strict `>`, "
        f"got {obs.resolution}"
    )


def test_site_a_pre_window_leak_flips_result_in_tie_scenario():
    """The decisive test: pre-window leak with the right price WOULD flip a
    tie-break under the old semantics; the fix must prevent that flip.

    Scenario:
      pre-window tick @ -500ms, price = 99  ← this must be IGNORED
      in-window ticks:
        ws + 2s,  100
        ws + 299s, 100  ← same as in-window open

    Without fix: binance_open = 99 (pre-window), close = 100 → 100 >= 99 → UP
    With fix:   binance_open = 100 (first in-window), close = 100 → 100 > 100 false → DOWN
    """
    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    buf.add_binance_trade(ws - 500, 99.0, 1.0)
    buf.add_binance_trade(ws + 2_000, 100.0, 1.0)
    buf.add_binance_trade(ws + 299_000, 100.0, 1.0)

    obs = buf.finalize()
    assert obs.resolution == "DOWN", (
        "pre-window leak must not become binance_open; flat in-window "
        "must resolve DOWN"
    )


def test_site_a_post_window_tick_is_not_the_close():
    """Ticks with ts > window_end must NOT be the close.

    Scenario:
      ws + 1s:   100  (open)
      ws + 299s: 105  (last in-window)
      ws + 305s:  90  (post-window leak — scheduler late)

    Without fix: close = 90 (post-window) → DOWN
    With fix:   close = 105 (last in-window) → UP
    """
    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    buf.add_binance_trade(ws + 1_000, 100.0, 1.0)
    buf.add_binance_trade(ws + 299_000, 105.0, 1.0)
    buf.add_binance_trade(ws + 305_000, 90.0, 1.0)  # post-window

    obs = buf.finalize()
    assert obs.resolution == "UP", (
        "close must be clipped to window_end; post-window leak ignored"
    )


def test_site_a_late_discovery_over_30s_still_unknown():
    """Preserve existing late_discovery safety: first in-window tick > 30s
    after window_start → UNKNOWN.
    """
    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    buf.add_binance_trade(ws + 45_000, 100.0, 1.0)  # 45s late
    buf.add_binance_trade(ws + 299_000, 101.0, 1.0)

    obs = buf.finalize()
    assert obs.resolution == "UNKNOWN"


def test_site_a_no_binance_ticks_resolves_unknown():
    """Empty buffer must emit UNKNOWN, not a bogus UP/DOWN from 0.0 sentinels."""
    market = _make_market()
    buf = WindowBuffer(market)
    obs = buf.finalize()
    assert obs.resolution == "UNKNOWN"


# ---------------------------------------------------------------------------
# Site C — build_snapshot_from_buffer + build_decision_snapshot
# ---------------------------------------------------------------------------


def test_site_c_build_snapshot_from_buffer_rejects_pre_window_tick():
    """px_open must be the first tick AT-OR-AFTER window_start, not the
    first tick ever observed in the buffer."""
    from polybot.research.strategy_sim import build_snapshot_from_buffer

    market = _make_market()
    ws = _ws_ms(market)
    buf = WindowBuffer(market)

    # Pre-window leak at 90 — must NOT become px_open
    buf.add_binance_trade(ws - 1_000, 90.0, 1.0)
    # In-window ticks: 100, 101, 102, 103, 104 between 1s-25s (entry at 30s)
    for i, px in enumerate([100.0, 101.0, 102.0, 103.0, 104.0]):
        buf.add_binance_trade(ws + 1_000 + i * 5_000, px, 1.0)

    snapshot = build_snapshot_from_buffer(buf, market, entry_time_s=30)
    assert snapshot is not None
    assert snapshot.px_open == 100.0, (
        f"px_open must be first in-window tick (100), not pre-window leak, "
        f"got {snapshot.px_open}"
    )


def test_site_c_build_decision_snapshot_rejects_pre_window_tick():
    """Mirror of the live path — the offline replay consumer must not use
    pre-window ticks as px_open."""
    from polybot.research.strategy_sim import build_decision_snapshot

    market = _make_market()
    ws = _ws_ms(market)
    obs = {
        "window_start": market.window_start.isoformat(),
        "binance_prices": [
            [ws - 1_000, 90.0],                    # pre-window leak
            [ws + 1_000, 100.0],                   # first in-window
            [ws + 6_000, 101.0],
            [ws + 11_000, 102.0],
            [ws + 16_000, 103.0],
            [ws + 21_000, 104.0],
        ],
    }
    snapshot = build_decision_snapshot(obs, entry_time_s=30)
    assert snapshot is not None
    assert snapshot.px_open == 100.0, (
        f"offline path: px_open must be first in-window tick, got "
        f"{snapshot.px_open}"
    )


# ---------------------------------------------------------------------------
# Site B — PaperTradingEngine.on_resolution
# ---------------------------------------------------------------------------


def _run_on_resolution_with_trades(
    monkeypatch,
    tmp_path,
    trades: list[list[float]],
    px_open: float,
    expected_resolution: str,
    direction: str = "BUY_YES",
    limit_price: float = 0.47,
):
    """Helper: set up engine + order, call on_resolution with given trades,
    return the resulting order from the store."""
    import asyncio
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from polybot.research import paper_trading_engine as paper_trading_engine_module
    from polybot.research.paper_trade_store import PaperTradeStore
    from polybot.research.paper_trading_engine import PaperOrder, PaperTradingEngine

    class _Stub:
        name = "stub"

        def decide(self, snapshot):
            return SimpleNamespace(
                should_trade=True, direction=direction, edge=0.05, confidence=0.8,
            )

    window_start = datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc)
    market = SimpleNamespace(
        market_id="m1", condition_id="c1",
        slug="btc-2026-04-09-0000",
        yes_token_id="yes", no_token_id="no",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=5),
        asset="btc", duration_minutes=5,
        resolution_source="binance",
    )
    store = PaperTradeStore(tmp_path / "paper_trades.jsonl", tmp_path / "paper_state.json")
    engine = PaperTradingEngine(store, _Stub())

    order = PaperOrder(
        order_id=PaperOrder.new_id(),
        slug=market.slug, asset=market.asset,
        duration_minutes=market.duration_minutes,
        window_start_iso=market.window_start.isoformat(),
        direction=direction,
        limit_price=limit_price,
        size_shares=10.0,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=int(window_start.timestamp() * 1000),
        status="PENDING",
    )
    order.px_open = px_open
    order.fill_mode = "maker"  # type: ignore[attr-defined]
    store.create_order(order)
    store.mark_filled(
        order.order_id, limit_price,
        int(window_start.timestamp() * 1000) + 62_000,
    )

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 2_000_000)

    buf = SimpleNamespace(binance_trades=trades)
    asyncio.run(engine.on_resolution(
        market.slug, buf, market,
        SimpleNamespace(resolution="UP", n_binance_ticks=len(trades)),
    ))

    # The store deletes resolved orders from _orders (see mark_resolved).
    # Read the outcome from summary counters.
    return store


def test_site_b_post_window_tick_is_clipped(tmp_path, monkeypatch):
    """Engine must not accept a binance tick with ts > window_end_ms as the
    close. Without the fix, a post-window tick flips the resolution.

    Scenario: px_open=100, in-window close=105, post-window leak=90.
    Without fix: close=90 → DOWN. With fix: close=105 → UP.
    """
    ws_ms_local = int(datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    we_ms_local = ws_ms_local + 5 * 60_000  # +5 min
    trades = [
        [ws_ms_local + 1_000, 100.0],    # in-window early tick
        [we_ms_local - 1_000, 105.0],    # last in-window tick
        [we_ms_local + 5_000, 90.0],     # post-window leak (should be ignored)
    ]
    store = _run_on_resolution_with_trades(
        monkeypatch, tmp_path,
        trades=trades, px_open=100.0, expected_resolution="UP",
        direction="BUY_YES", limit_price=0.47,
    )
    # BUY_YES wins iff resolution == UP.
    # - post-window tick CLIPPED → close=105 → UP → BUY_YES wins
    # - if the clip is broken → close=90 → DOWN → BUY_YES loses
    assert store.total_wins == 1, (
        f"post-window tick must be clipped → UP → BUY_YES wins. "
        f"store.total_wins={store.total_wins}, total_losses={store.total_losses}"
    )
    assert store.total_losses == 0


def test_site_b_tie_window_resolves_down(tmp_path, monkeypatch):
    """Engine must resolve flat windows (close == px_open) as DOWN via strict `>`.

    Without fix: close=100, px_open=100 → 100 >= 100 → UP.
    With fix:   close=100, px_open=100 → 100 > 100 false → DOWN.
    """
    ws_ms_local = int(datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    trades = [
        [ws_ms_local + 1_000, 100.0],
        [ws_ms_local + 200_000, 100.0],
    ]
    store = _run_on_resolution_with_trades(
        monkeypatch, tmp_path,
        trades=trades, px_open=100.0, expected_resolution="DOWN",
        direction="BUY_YES", limit_price=0.47,
    )
    # With strict `>` → flat (100==100) → DOWN → BUY_YES loses
    assert store.total_losses == 1, (
        f"flat window must resolve DOWN via strict `>` → BUY_YES loses. "
        f"store.total_wins={store.total_wins}, total_losses={store.total_losses}"
    )
    assert store.total_wins == 0
