"""Regression tests for :mod:`polybot.research.paper_trading_engine`.

Focus: the tick-shape unpack bug in ``_attempt_early_limit``.

Historical context
------------------
``WindowBuffer.binance_trades`` can hold either a 2-tuple
``[ts_ms, price]`` (legacy, when ``is_buyer_maker`` is not supplied) or
a 3-tuple ``[ts_ms, price, is_buyer_maker]`` (current aggTrade path, see
``five_min_recorder.WindowBuffer.add_binance_trade``). An earlier version
of ``_attempt_early_limit`` did ``for ts, px in binance_ticks`` which
raises ``ValueError: too many values to unpack (expected 2)`` against
the 3-tuple shape and flooded the recorder log with tracebacks on
2026-04-16. Commit ``4118012`` fixed the production path by switching
to positional indexing (``t[0]`` / ``t[1]``). These tests lock that
contract in so the regression can't come back via a refactor.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import polybot.research.paper_trading_engine as paper_trading_engine_module
from polybot.research.paper_trade_store import PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _EarlyLimitStrategy:
    """Minimal strategy stub exposing the early-limit knobs the engine reads.

    ``_attempt_early_limit`` only uses ``getattr(self.strategy, ...)`` access
    so a plain object with the right attributes is sufficient.
    """

    early_limit_enabled = True
    early_limit_timeout_s = 90
    early_limit_min_momentum_bps = 2.0
    early_limit_discounts_c = (3, 6, 10)
    max_market_spread_c = 5.0
    max_entry_price = 0.95
    asset_allowlist: tuple[str, ...] = ()
    asset_blocklist: tuple[str, ...] = ()
    asset_duration_blocklist: tuple[tuple[str, int], ...] = ()
    early_limit_ab_pct = 100.0

    def compute_midpoint(self, asset: str, bias_tracker: object = None) -> float:
        return 0.50


def _make_market(
    *, asset: str = "btc", duration_minutes: int = 5, slug: str = "btc-test-early-limit"
) -> SimpleNamespace:
    window_start = datetime(2026, 4, 16, 0, 0, tzinfo=timezone.utc)
    return SimpleNamespace(
        market_id="market-1",
        condition_id="condition-1",
        slug=slug,
        yes_token_id="yes-token",
        no_token_id="no-token",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=duration_minutes),
        asset=asset,
        duration_minutes=duration_minutes,
        resolution_source="binance",
    )


def _make_buffer(
    market: SimpleNamespace,
    *,
    binance_trades: list[list[float]],
    ask: float = 0.52,
    bid: float = 0.48,
    book_ts_ms: int | None = None,
) -> SimpleNamespace:
    ws_ms = int(market.window_start.timestamp() * 1000)
    ts = ws_ms if book_ts_ms is None else book_ts_ms
    return SimpleNamespace(
        market=market,
        polymarket_best_ask=[[ts, ask]],
        polymarket_best_bid=[[ts, bid]],
        polymarket_mid=[],
        polymarket_bid_depth=[[ts, 100.0]],
        polymarket_ask_depth=[[ts, 100.0]],
        binance_trades=binance_trades,
        binance_depth=[],
        chainlink_prices=[],
        raw_ticks=[],
    )


def _make_engine(tmp_path: Path) -> PaperTradingEngine:
    store = PaperTradeStore(tmp_path / "paper_trades.jsonl", tmp_path / "paper_state.json")
    return PaperTradingEngine(store, _EarlyLimitStrategy(), latency_ms=0)


def _run_early_limit(
    engine: PaperTradingEngine,
    market: SimpleNamespace,
    buf: SimpleNamespace,
    *,
    now_ms: int,
    monkeypatch: pytest.MonkeyPatch,
) -> bool:
    """Invoke ``_attempt_early_limit`` with the pending queue pre-seeded.

    ``on_discovery`` initialises ``_pending_early_limit`` and stamps the
    slug. We bypass it here to exercise the direct code path under test.
    """
    engine._pending_early_limit = {market.slug: now_ms - 1_000}  # seeded 1s ago
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: now_ms)
    return asyncio.run(engine._attempt_early_limit(market.slug, buf, market))


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------


def test_attempt_early_limit_accepts_3tuple_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3-tuple ``[ts, price, is_buyer_maker]`` is the current aggTrade shape.

    Before commit ``4118012`` this raised ``ValueError: too many values to
    unpack`` from ``for ts, px in binance_ticks``. The fix uses positional
    indexing so 3-tuples must round-trip cleanly and the method must
    complete without raising.
    """
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    now_ms = ws_ms + 10_000  # 10s into window

    # Three upward ticks in the prior 120s window -> positive momentum.
    binance_trades = [
        [now_ms - 90_000, 100.0, 0],
        [now_ms - 60_000, 100.5, 1],
        [now_ms - 30_000, 101.0, 0],
    ]
    buf = _make_buffer(market, binance_trades=binance_trades, book_ts_ms=ws_ms)
    engine = _make_engine(tmp_path)

    # Must not raise ValueError/TypeError on the unpack.
    result = _run_early_limit(engine, market, buf, now_ms=now_ms, monkeypatch=monkeypatch)

    # Return is either True (placed / stop retrying) or None (implicit return
    # on short-circuit paths). Critically: no unpack exception propagated.
    assert result in (True, False, None)
    # Positive momentum + book present => OCA ladder should be placed.
    assert market.slug in engine._entry_slugs
    orders = engine.store.get_orders_for_slug(market.slug)
    assert len(orders) >= 1
    # All orders placed by this path are maker limits in the BUY direction.
    assert all(o.fill_mode == "maker" for o in orders)
    assert all(o.direction in ("BUY_YES", "BUY_NO") for o in orders)


def test_attempt_early_limit_accepts_2tuple_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2-tuple ``[ts, price]`` is the fallback shape when ``is_buyer_maker``
    is unavailable. Both shapes must be handled by the same code path."""
    market = _make_market(slug="btc-2tuple-early-limit")
    ws_ms = int(market.window_start.timestamp() * 1000)
    now_ms = ws_ms + 10_000

    binance_trades = [
        [now_ms - 90_000, 200.0],
        [now_ms - 60_000, 200.6],
        [now_ms - 30_000, 201.2],
    ]
    buf = _make_buffer(market, binance_trades=binance_trades, book_ts_ms=ws_ms)
    engine = _make_engine(tmp_path)

    result = _run_early_limit(engine, market, buf, now_ms=now_ms, monkeypatch=monkeypatch)
    assert result in (True, False, None)
    assert market.slug in engine._entry_slugs


def test_attempt_early_limit_accepts_mixed_shape_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the recorder flips is_buyer_maker availability mid-window, the
    buffer can legitimately contain mixed 2- and 3-tuples. Neither shape
    may raise at unpack time."""
    market = _make_market(slug="btc-mixed-early-limit")
    ws_ms = int(market.window_start.timestamp() * 1000)
    now_ms = ws_ms + 10_000

    binance_trades = [
        [now_ms - 100_000, 50.0],              # 2-tuple
        [now_ms - 70_000, 50.3, 1],            # 3-tuple
        [now_ms - 40_000, 50.6],               # 2-tuple
        [now_ms - 10_000, 50.9, 0],            # 3-tuple
    ]
    buf = _make_buffer(market, binance_trades=binance_trades, book_ts_ms=ws_ms)
    engine = _make_engine(tmp_path)

    result = _run_early_limit(engine, market, buf, now_ms=now_ms, monkeypatch=monkeypatch)
    assert result in (True, False, None)


def test_attempt_early_limit_handles_empty_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty buffer is a common pre-WS-connect state. The method must
    exit gracefully (insufficient ticks path), never raise."""
    market = _make_market(slug="btc-empty-early-limit")
    ws_ms = int(market.window_start.timestamp() * 1000)
    now_ms = ws_ms + 10_000

    buf = _make_buffer(market, binance_trades=[], book_ts_ms=ws_ms)
    engine = _make_engine(tmp_path)

    # Should not raise; should return without placing orders.
    result = _run_early_limit(engine, market, buf, now_ms=now_ms, monkeypatch=monkeypatch)
    assert result in (True, False, None)
    assert not engine.store.get_orders_for_slug(market.slug)
