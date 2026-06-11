"""Focused tests for maker paper-trading behavior."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import polybot.research.paper_trading_engine as paper_trading_engine_module
from polybot.research.paper_trade_store import PaperOrder, PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine


class StrategyStub:
    """Return a fixed signal for paper-engine tests."""

    def __init__(self, direction: str, edge: float = 0.05, confidence: float = 0.8,
                 fill_mode: str = "taker") -> None:
        self._signal = SimpleNamespace(direction=direction, edge=edge, confidence=confidence,
                                       fill_mode=fill_mode)

    def generate_signal(self, snap: object, **kwargs: object) -> SimpleNamespace:
        return self._signal

    def compute_midpoint(self, asset: str, bias_tracker: object = None) -> float:
        return 0.50


def _make_market(*, asset: str = "btc", duration_minutes: int = 5) -> SimpleNamespace:
    window_start = datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc)
    return SimpleNamespace(
        market_id="market-1",
        condition_id="condition-1",
        slug="btc-2026-04-09-0000",
        yes_token_id="yes-token",
        no_token_id="no-token",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=duration_minutes),
        asset=asset,
        duration_minutes=duration_minutes,
        resolution_source="binance",
    )


def _make_store(tmp_path: Path) -> PaperTradeStore:
    return PaperTradeStore(tmp_path / "paper_trades.jsonl", tmp_path / "paper_state.json")


def _make_order(
    store: PaperTradeStore,
    market: SimpleNamespace,
    *,
    direction: str = "BUY_YES",
    limit_price: float = 0.47,
    size_shares: float = 10.0,
    created_at_ms: int | None = None,
) -> PaperOrder:
    order = PaperOrder(
        order_id=PaperOrder.new_id(),
        slug=market.slug,
        asset=market.asset,
        duration_minutes=market.duration_minutes,
        window_start_iso=market.window_start.isoformat(),
        direction=direction,
        limit_price=limit_price,
        size_shares=size_shares,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=(
            created_at_ms if created_at_ms is not None else int(market.window_start.timestamp() * 1000)
        ),
        status="PENDING",
    )
    store.create_order(order)
    return order


def _make_buffer(market: SimpleNamespace, *, ask: float = 0.52, bid: float = 0.48) -> SimpleNamespace:
    ws_ms = int(market.window_start.timestamp() * 1000)
    return SimpleNamespace(
        market=market,
        polymarket_best_ask=[[ws_ms, ask]],
        polymarket_best_bid=[[ws_ms, bid]],
        polymarket_mid=[],
        polymarket_bid_depth=[[ws_ms, 100.0]],
        polymarket_ask_depth=[[ws_ms, 100.0]],
        binance_trades=[],
        binance_depth=[],
        chainlink_prices=[],
        raw_ticks=[],
    )


def test_on_entry_creates_taker_filled_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), latency_ms=0)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.45, poly_ask_at_entry=0.55),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    active_orders = store.get_active_orders()
    assert len(active_orders) == 1
    assert active_orders[0].status == "FILLED"
    assert active_orders[0].fill_price == pytest.approx(0.52)
    assert store.total_fills == 1


def test_taker_buy_yes_fills_at_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Taker BUY_YES fills at the current best ask."""
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES", edge=0.05), latency_ms=0)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.40, poly_ask_at_entry=0.60),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.fill_price == pytest.approx(0.52)
    assert order.status == "FILLED"


def test_taker_fixed_share_sizing_drives_depth_impact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Depth impact must use fixed shares when configured, not USD-derived shares."""
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.50, bid=0.49)
    buf.polymarket_ask_depth = [[ws_ms, 20.0]]
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(
        store,
        StrategyStub("BUY_YES", edge=0.05),
        size_usd=50.0,
        size_shares=1.0,
        latency_ms=0,
    )

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.49, poly_ask_at_entry=0.50),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.size_shares == pytest.approx(1.0)
    assert order.fill_price == pytest.approx(0.50)


def test_taker_buy_no_fills_at_1_minus_bid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Taker BUY_NO fills at 1 - current_bid (the NO ask price)."""
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_NO", edge=0.05), latency_ms=0)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.40, poly_ask_at_entry=0.60),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.fill_price == pytest.approx(0.52)  # 1 - 0.48 = 0.52
    assert order.status == "FILLED"


def test_check_fills_detects_ask_crossing_bid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))
    order = _make_order(store, market, direction="BUY_YES", limit_price=0.47)
    ws_ms = int(market.window_start.timestamp() * 1000)

    buf.polymarket_best_ask = [
        [ws_ms + 61_000, 0.48],
        [ws_ms + 62_000, 0.46],
    ]
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    filled = store.get_orders_for_slug(market.slug)[0]
    assert filled.order_id == order.order_id
    assert filled.status == "FILLED"
    assert filled.fill_price == pytest.approx(0.47)
    assert filled.fill_ts_ms == ws_ms + 62_000


def test_check_fills_no_fill_when_ask_stays_above(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))
    _make_order(store, market, direction="BUY_YES", limit_price=0.47)
    ws_ms = int(market.window_start.timestamp() * 1000)

    buf.polymarket_best_ask = [
        [ws_ms + 61_000, 0.55],
        [ws_ms + 62_000, 0.54],
    ]
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    active = store.get_orders_for_slug(market.slug)[0]
    assert active.status == "PENDING"
    assert store.total_fills == 0


def test_check_fills_ignores_book_data_before_order_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))
    ws_ms = int(market.window_start.timestamp() * 1000)
    created_at_ms = ws_ms + 65_000
    _make_order(
        store,
        market,
        direction="BUY_YES",
        limit_price=0.47,
        created_at_ms=created_at_ms,
    )

    buf.polymarket_best_ask = [
        [ws_ms + 62_000, 0.46],
        [ws_ms + 64_000, 0.45],
    ]
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    active = store.get_orders_for_slug(market.slug)[0]
    assert active.status == "PENDING"
    assert active.fill_price is None


def test_check_fills_expires_at_flatten_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))
    _make_order(store, market, direction="BUY_YES", limit_price=0.47)
    ws_ms = int(market.window_start.timestamp() * 1000)

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 271_000)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    assert store.get_orders_for_slug(market.slug) == []
    assert store.total_expired == 1


def test_buy_no_fill_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_NO"))
    _make_order(store, market, direction="BUY_NO", limit_price=0.47)
    ws_ms = int(market.window_start.timestamp() * 1000)

    buf.polymarket_best_bid = [
        [ws_ms + 61_000, 0.52],
        [ws_ms + 62_000, 0.53],
    ]
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    active = store.get_orders_for_slug(market.slug)[0]
    assert active.status == "FILLED"
    assert active.fill_price == pytest.approx(0.47)


def test_taker_skips_when_no_ask_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Taker BUY_YES skips when no ask available in the book."""
    market = _make_market()
    buf = _make_buffer(market)
    buf.polymarket_best_ask = []  # no ask data
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES", edge=0.05))

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.46, poly_ask_at_entry=None),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 1_000_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_taker_skips_when_no_bid_for_buy_no(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Taker BUY_NO skips when no bid available in the book."""
    market = _make_market()
    buf = _make_buffer(market)
    buf.polymarket_best_bid = []  # no bid data
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_NO", edge=0.05))

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=None, poly_ask_at_entry=0.55),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 1_000_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_low_confidence_is_not_filtered_without_strategy_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES", confidence=0.2))

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.45, poly_ask_at_entry=0.55),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.status == "FILLED"
    assert order.signal_confidence == pytest.approx(0.2)


def test_strategy_min_confidence_filters_5m_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES", confidence=0.2)
    strategy.min_confidence_5m = 0.5  # type: ignore[attr-defined]
    engine = PaperTradingEngine(store, strategy)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.45, poly_ask_at_entry=0.55),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_strategy_spread_filter_is_lane_specific(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.53, bid=0.47)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES")
    strategy.max_spread_at_create_c = 5.0  # type: ignore[attr-defined]
    engine = PaperTradingEngine(store, strategy)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.47, poly_ask_at_entry=0.53),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_strategy_max_entry_price_can_tighten_engine_backstop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES")
    strategy.max_entry_price = 0.50  # type: ignore[attr-defined]
    engine = PaperTradingEngine(store, strategy)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.48, poly_ask_at_entry=0.52),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_strategy_max_entry_price_cannot_loosen_engine_backstop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.96, bid=0.94)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES")
    strategy.max_entry_price = 0.99  # type: ignore[attr-defined]
    engine = PaperTradingEngine(store, strategy)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.94, poly_ask_at_entry=0.96),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    assert store.get_active_orders() == []


def test_on_resolution_uses_zero_maker_fee(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES", fill_mode="maker"))
    order = _make_order(store, market, direction="BUY_YES", limit_price=0.47, size_shares=10.0)
    order.px_open = 94_000.0  # needed for consistent resolution
    order.fill_mode = "maker"  # type: ignore[attr-defined]  # maker = 0 fee
    store.mark_filled(order.order_id, 0.47, int(market.window_start.timestamp() * 1000) + 62_000)
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 2_000_000)

    # Buffer needs binance_trades so resolution can compute close >= open
    buf = SimpleNamespace(binance_trades=[[2_000_000, 94_100.0]])  # close > open = UP

    asyncio.run(
        engine.on_resolution(
            market.slug,
            buf,
            market,
            SimpleNamespace(resolution="UP"),
        )
    )

    summary = store.get_summary()
    assert summary["cumulative_pnl"] == pytest.approx(5.3)
    assert summary["wins"] == 1
    assert summary["losses"] == 0


def test_zero_pnl_not_counted_as_loss(tmp_path: Path) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    order = _make_order(store, market)

    store.mark_resolved(order.order_id, "UP", 0.0, 3_000_000)

    assert store.total_wins == 0
    assert store.total_losses == 0


def test_expired_counter_increments(tmp_path: Path) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    order = _make_order(store, market)

    store.mark_expired(order.order_id)

    assert store.total_expired == 1


def test_fill_rate_in_summary(tmp_path: Path) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    filled = _make_order(store, market, limit_price=0.47)
    missed_one = _make_order(store, market, limit_price=0.48)
    missed_two = _make_order(store, market, limit_price=0.49)

    store.mark_filled(filled.order_id, 0.47, 1_000_000)
    store.mark_expired(missed_one.order_id)
    store.mark_expired(missed_two.order_id)

    summary = store.get_summary()
    assert summary["total_fills"] == 1
    assert summary["total_expired"] == 2
    assert summary["fill_rate"] == pytest.approx(33.3)


def test_pass_counter(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    store.record_pass()

    assert store.total_passes == 1


def test_unknown_resolution_voided_not_loss(tmp_path: Path) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    order = _make_order(store, market, direction="BUY_YES", limit_price=0.50)
    store.mark_filled(order.order_id, 0.50, int(market.window_start.timestamp() * 1000) + 65_000)

    obs = SimpleNamespace(resolution="UNKNOWN")
    buf = _make_buffer(market)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))

    asyncio.run(engine.on_resolution(market.slug, buf, market, obs))

    summary = store.get_summary()
    assert store.total_wins == 0
    assert store.total_losses == 0
    assert store.cumulative_pnl == 0.0
    assert store.total_fills == 1
    assert store.total_expired == 0
    assert store.total_voided == 1
    assert summary["fill_rate"] == 100.0


def test_order_has_full_decision_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES", edge=0.05)
    strategy.use_t_distribution = True
    strategy.t_df_default = 5.0
    engine = PaperTradingEngine(store, strategy, max_entry_price=1.0, entry_time_s=60)
    ws_ms = int(market.window_start.timestamp() * 1000)

    snap = SimpleNamespace(
        poly_bid_at_entry=0.47,
        poly_ask_at_entry=0.53,
        px_open=94_000.0,
        px_at_entry=94_100.0,
        realized_vol_to_entry=0.0015,
        ewma_vol_to_entry=0.0018,
        excess_kurtosis_to_entry=2.5,
        poly_spread_cents=6.0,
        duration_minutes=5,
        entry_time_s=60,
    )
    buf.polymarket_best_bid = [[ws_ms + 64_000, 0.47]]
    buf.polymarket_best_ask = [[ws_ms + 64_000, 0.53]]
    buf.polymarket_bid_depth = [[ws_ms + 64_000, 120.0]]
    buf.polymarket_ask_depth = [[ws_ms + 64_000, 80.0]]

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: snap,
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 65_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.fair_value == pytest.approx(0.55, abs=0.01)
    assert order.px_open == 94_000.0
    assert order.px_at_entry == 94_100.0
    assert order.realized_vol == pytest.approx(0.0015)
    assert order.ewma_vol == pytest.approx(0.0018)
    assert order.excess_kurtosis == pytest.approx(2.5)
    assert order.t_df_used == pytest.approx(5.0)
    assert order.poly_bid_at_create == pytest.approx(0.47)
    assert order.poly_ask_at_create == pytest.approx(0.53)
    assert order.poly_mid_at_create == pytest.approx(0.50)
    assert order.spread_cents_at_create == pytest.approx(6.0)
    assert order.bid_depth_at_create == pytest.approx(120.0)
    assert order.ask_depth_at_create == pytest.approx(80.0)
    assert order.depth_imbalance_at_create == pytest.approx(0.2)
    assert order.half_spread_used == pytest.approx(0.03)
    assert order.quote_mode == "momentum"
    assert order.secs_into_window == pytest.approx(65.0)


def test_bayesian_yes_fill_decreases_up(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.2)

    assert engine._bayesian_post_fill_update(0.55, "BUY_YES", 0.2) == pytest.approx(0.449, abs=0.01)


def test_bayesian_no_fill_increases_up(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_NO"), informed_alpha=0.2)

    posterior = engine._bayesian_post_fill_update(0.45, "BUY_NO", 0.2)
    assert posterior > 0.45
    assert posterior == pytest.approx(0.551, abs=0.01)


def test_bayesian_alpha_zero_no_change(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.0)

    assert engine._bayesian_post_fill_update(0.55, "BUY_YES", 0.0) == pytest.approx(0.55)


def test_bayesian_symmetric(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.2)

    p_yes = engine._bayesian_post_fill_update(0.55, "BUY_YES", 0.2)
    p_no = engine._bayesian_post_fill_update(0.45, "BUY_NO", 0.2)
    assert p_yes == pytest.approx(1.0 - p_no, abs=0.001)


def test_adverse_selection_flagged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    order = _make_order(store, market, direction="BUY_YES", limit_price=0.50)
    order.fair_value = 0.52
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market)

    buf.polymarket_best_ask = [[ws_ms + 62_000, 0.49]]
    buf.polymarket_best_bid = [[ws_ms + 62_000, 0.48]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.2)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    assert store.total_fills == 1
    order_after = store._orders[order.order_id]
    assert order_after.posterior_after_fill is not None
    assert order_after.posterior_after_fill < 0.50
    assert order_after.adversely_selected is True
    assert order_after.post_fill_edge is not None
    assert order_after.post_fill_edge < 0


def test_fill_timing_and_context_sensors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    ws_ms = int(market.window_start.timestamp() * 1000)
    order = _make_order(store, market, limit_price=0.50, created_at_ms=ws_ms + 60_000)
    order.fair_value = 0.55
    order.px_open = 94_000.0
    order.px_at_entry = 94_100.0
    buf = _make_buffer(market)

    buf.polymarket_best_ask = [[ws_ms + 90_000, 0.49]]
    buf.polymarket_best_bid = [[ws_ms + 90_000, 0.48]]
    buf.polymarket_bid_depth = [[ws_ms + 90_000, 150.0]]
    buf.polymarket_ask_depth = [[ws_ms + 90_000, 50.0]]
    buf.binance_trades = [[ws_ms + 60_000, 94_100.0], [ws_ms + 90_000, 94_250.0]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), entry_time_s=60)

    asyncio.run(engine.check_fills(market.slug, buf, market))

    filled = store._orders[order.order_id]
    assert store.total_fills == 1
    assert filled.seconds_resting == pytest.approx(30.0, abs=1.0)
    assert filled.secs_from_entry_to_fill == pytest.approx(30.0, abs=1.0)
    assert filled.fill_pct_of_window == pytest.approx(0.3, abs=0.001)
    assert filled.poly_bid_at_fill == pytest.approx(0.48)
    assert filled.poly_ask_at_fill == pytest.approx(0.49)
    assert filled.poly_mid_at_fill == pytest.approx(0.485)
    assert filled.spread_cents_at_fill == pytest.approx(1.0)
    assert filled.bid_depth_at_fill == pytest.approx(150.0)
    assert filled.ask_depth_at_fill == pytest.approx(50.0)
    assert filled.depth_imbalance_at_fill == pytest.approx(0.5)
    assert filled.binance_price_at_fill == pytest.approx(94_250.0)
    assert filled.binance_move_since_entry_bps == pytest.approx(15.9, abs=0.1)
    assert filled.binance_move_since_open_bps == pytest.approx(26.6, abs=0.1)


def test_binary_spread_wider_at_half() -> None:
    s_min, c1, g_t = 0.01, 0.08, 0.80

    assert (s_min + c1 * 0.50 * 0.50 * g_t) > (s_min + c1 * 0.90 * 0.10 * g_t)


def test_taker_fill_records_correct_quote_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Taker order records model name as quote_mode."""
    market = _make_market()
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    strategy = StrategyStub("BUY_YES", edge=0.05)
    engine = PaperTradingEngine(store, strategy, latency_ms=0)
    ws_ms = int(market.window_start.timestamp() * 1000)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(
            poly_bid_at_entry=0.45,
            poly_ask_at_entry=0.55,
            px_open=94_000.0,
            px_at_entry=94_100.0,
            realized_vol_to_entry=0.001,
            ewma_vol_to_entry=None,
            excess_kurtosis_to_entry=None,
            poly_spread_cents=10.0,
            duration_minutes=5,
            entry_time_s=120,
        ),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    order = store.get_active_orders()[0]
    assert order.fill_price == pytest.approx(0.52)
    assert order.status == "FILLED"
    assert order.quote_mode == "momentum"


def test_markout_computed_on_subsequent_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    ws_ms = int(market.window_start.timestamp() * 1000)
    order = _make_order(store, market, limit_price=0.50, created_at_ms=ws_ms + 60_000)
    order.fair_value = 0.55
    order.px_open = 94_000.0
    order.px_at_entry = 94_100.0
    buf = _make_buffer(market)

    buf.polymarket_best_ask = [[ws_ms + 62_000, 0.49], [ws_ms + 67_000, 0.52], [ws_ms + 92_000, 0.53]]
    buf.polymarket_best_bid = [[ws_ms + 62_000, 0.48], [ws_ms + 67_000, 0.51], [ws_ms + 92_000, 0.52]]
    buf.binance_trades = [[ws_ms + 62_000, 94_150.0], [ws_ms + 67_000, 94_175.0], [ws_ms + 92_000, 94_300.0]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 65_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.15)

    asyncio.run(engine.check_fills(market.slug, buf, market))
    assert store.total_fills == 1
    assert order.poly_mid_at_fill == pytest.approx(0.485)

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 95_000)
    asyncio.run(engine.check_fills(market.slug, buf, market))

    assert order.post_fill_move_5s_bps is not None
    assert order.post_fill_move_15s_bps is not None
    assert order.post_fill_move_30s_bps == pytest.approx(400.0)
    assert order.post_fill_move_60s_bps is None
    assert order.binance_move_5s_post_fill_bps is not None
    assert order.binance_move_30s_post_fill_bps == pytest.approx(15.9, abs=0.1)


def test_buy_no_markout_negated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BUY_NO markouts should be negated: rising mid = adverse = negative markout."""
    market = _make_market()
    store = _make_store(tmp_path)
    ws_ms = int(market.window_start.timestamp() * 1000)
    order = _make_order(store, market, direction="BUY_NO", limit_price=0.50, created_at_ms=ws_ms + 60_000)
    order.fair_value = 0.45
    order.px_open = 94_000.0
    order.px_at_entry = 93_900.0
    buf = _make_buffer(market)

    # BUY_NO fill: YES bid must rise to >= 1 - limit_price = 0.50
    # Then mid rises further — adverse for BUY_NO holder
    buf.polymarket_best_ask = [[ws_ms + 62_000, 0.51], [ws_ms + 67_000, 0.55], [ws_ms + 92_000, 0.56]]
    buf.polymarket_best_bid = [[ws_ms + 62_000, 0.50], [ws_ms + 67_000, 0.54], [ws_ms + 92_000, 0.55]]
    # Binance rises — also adverse for BUY_NO
    buf.binance_trades = [[ws_ms + 62_000, 93_850.0], [ws_ms + 67_000, 94_000.0], [ws_ms + 92_000, 94_200.0]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 65_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_NO"), informed_alpha=0.15)

    # Fill the order
    asyncio.run(engine.check_fills(market.slug, buf, market))
    assert store.total_fills == 1
    assert order.poly_mid_at_fill == pytest.approx(0.505)

    # Compute markouts
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 95_000)
    asyncio.run(engine.check_fills(market.slug, buf, market))

    # Poly markout: mid went UP (0.505 -> 0.545), adverse for BUY_NO -> should be NEGATIVE
    assert order.post_fill_move_5s_bps is not None
    assert order.post_fill_move_5s_bps < 0, "Rising mid should be negative markout for BUY_NO"

    # Poly 30s markout
    assert order.post_fill_move_30s_bps is not None
    assert order.post_fill_move_30s_bps < 0, "Rising mid should be negative markout for BUY_NO"

    # Binance markout: price went UP (93850 -> 94200), adverse for BUY_NO -> should be NEGATIVE
    assert order.binance_move_30s_post_fill_bps is not None
    assert order.binance_move_30s_post_fill_bps < 0, "Rising Binance should be negative markout for BUY_NO"

    # Binance move since entry: price went DOWN then UP, net move from fill adverse
    assert order.binance_move_since_entry_bps is not None


def test_post_fill_action_updates_when_markout_turns_negative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    ws_ms = int(market.window_start.timestamp() * 1000)
    order = _make_order(store, market, limit_price=0.50)
    order.fair_value = 0.52
    buf = _make_buffer(market)

    buf.polymarket_best_ask = [[ws_ms + 62_000, 0.49], [ws_ms + 92_000, 0.46]]
    buf.polymarket_best_bid = [[ws_ms + 62_000, 0.48], [ws_ms + 92_000, 0.45]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 65_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), informed_alpha=0.2)

    asyncio.run(engine.check_fills(market.slug, buf, market))
    assert order.post_fill_action == "hold"

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 95_000)
    asyncio.run(engine.check_fills(market.slug, buf, market))

    assert order.post_fill_move_30s_bps == pytest.approx(-300.0)
    assert order.post_fill_action == "scratch"


def test_resolution_context_sensors_populated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = _make_market()
    store = _make_store(tmp_path)
    order = _make_order(store, market, direction="BUY_YES", limit_price=0.47, size_shares=10.0)
    order.px_open = 94_000.0
    order.fill_mode = "maker"  # type: ignore[attr-defined]
    ws_ms = int(market.window_start.timestamp() * 1000)
    store.mark_filled(order.order_id, 0.47, ws_ms + 62_000)
    buf = _make_buffer(market)

    buf.binance_trades = [[ws_ms + 62_000, 94_100.0], [ws_ms + 299_000, 94_300.0]]
    buf.polymarket_best_bid = [[ws_ms + 299_000, 0.54]]
    buf.polymarket_best_ask = [[ws_ms + 299_000, 0.56]]

    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 300_000)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))

    asyncio.run(
        engine.on_resolution(
            market.slug,
            buf,
            market,
            SimpleNamespace(resolution="UP"),
        )
    )

    assert order.pnl_per_share == pytest.approx(0.53)
    assert order.binance_close == pytest.approx(94_300.0)
    assert order.total_window_move_bps == pytest.approx(31.9, abs=0.1)
    assert order.poly_mid_at_resolution == pytest.approx(0.55)


def test_paper_order_backward_compat() -> None:
    order = PaperOrder(
        order_id="test",
        slug="test",
        asset="btc",
        duration_minutes=5,
        window_start_iso="2026-01-01T00:00:00+00:00",
        direction="BUY_YES",
        limit_price=0.50,
        size_shares=10.0,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=1000,
        status="PENDING",
    )

    assert order.fair_value is None
    assert order.posterior_after_fill is None
    assert order.post_fill_move_30s_bps is None
    assert order.post_fill_action is None
    assert order.binance_close is None


def test_on_entry_skips_slug_already_loaded_from_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _make_market()
    buf = _make_buffer(market)
    store = _make_store(tmp_path)
    existing = _make_order(store, market, direction="BUY_YES", limit_price=0.47)
    store.save_state()

    restarted_store = _make_store(tmp_path)
    restarted_store.load_state()
    ws_ms = int(market.window_start.timestamp() * 1000)
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 120_000)
    engine = PaperTradingEngine(restarted_store, StrategyStub("BUY_YES"))

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.47, poly_ask_at_entry=0.90),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 1_000_000)

    asyncio.run(engine.on_entry(market.slug, buf, market))

    active_orders = restarted_store.get_active_orders()
    assert len(active_orders) == 1
    assert active_orders[0].order_id == existing.order_id


def test_load_state_rebuilds_from_journal_and_prunes_terminal_orders(tmp_path: Path) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_state.json"
    order = PaperOrder(
        order_id="terminal-order",
        slug="btc-window",
        asset="btc",
        duration_minutes=5,
        window_start_iso="2026-04-09T00:00:00+00:00",
        direction="BUY_YES",
        limit_price=0.47,
        size_shares=10.0,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=1_000,
        status="EXPIRED",
    )
    journal_path.write_text(
        "\n".join(
            [
                json.dumps({"event": "create", "order": {**order.__dict__, "status": "PENDING"}}),
                json.dumps({"event": "expire", "order": order.__dict__}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    state_path.write_text(
        json.dumps(
            {
                "orders": {
                    order.order_id: {**order.__dict__, "status": "PENDING"},
                },
                "total_signals": 1,
                "total_fills": 0,
                "total_expired": 0,
                "total_wins": 0,
                "total_losses": 0,
                "total_passes": 2,
                "total_voided": 0,
                "cumulative_pnl": 0.0,
            }
        ),
        encoding="utf-8",
    )

    store = PaperTradeStore(journal_path, state_path)
    store.load_state()

    assert store.get_active_orders() == []
    summary = store.get_summary()
    assert summary["total_signals"] == 1
    assert summary["total_expired"] == 1
    assert summary["passes"] == 2


def test_journal_rebuild_skips_corrupt_lines(tmp_path: Path) -> None:
    """A corrupt JSON line should be skipped, not abort the entire rebuild."""
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_state.json"
    good_order = PaperOrder(
        order_id="good-order",
        slug="btc-window",
        asset="btc",
        duration_minutes=5,
        window_start_iso="2026-04-09T00:00:00+00:00",
        direction="BUY_YES",
        limit_price=0.47,
        size_shares=10.0,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=1_000,
        status="PENDING",
    )
    journal_path.write_text(
        "\n".join([
            json.dumps({"event": "create", "order": good_order.__dict__}),
            '{"event": "create", "order": CORRUPT_JSON_HERE',  # corrupt line
            json.dumps({
                "event": "fill",
                "order": {**good_order.__dict__, "status": "FILLED", "fill_price": 0.47, "fill_ts_ms": 2_000},
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    state_path.write_text(json.dumps({"total_passes": 0}), encoding="utf-8")

    store = PaperTradeStore(journal_path, state_path)
    store.load_state()

    assert store.total_signals == 1
    assert store.total_fills == 1
    assert len(store.get_active_orders()) == 1


def test_journal_rebuild_handles_extra_fields(tmp_path: Path) -> None:
    """Orders with extra fields (from a newer schema) should load without crashing."""
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_state.json"
    order_data = {
        "order_id": "extra-fields",
        "slug": "btc-window",
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_iso": "2026-04-09T00:00:00+00:00",
        "direction": "BUY_YES",
        "limit_price": 0.47,
        "size_shares": 10.0,
        "signal_edge": 0.05,
        "signal_confidence": 0.8,
        "created_at_ms": 1_000,
        "status": "PENDING",
        "future_field_that_does_not_exist": 42,
    }
    journal_path.write_text(
        json.dumps({"event": "create", "order": order_data}) + "\n",
        encoding="utf-8",
    )
    state_path.write_text(json.dumps({"total_passes": 0}), encoding="utf-8")

    store = PaperTradeStore(journal_path, state_path)
    store.load_state()

    assert store.total_signals == 1
    assert store.get_active_orders()[0].order_id == "extra-fields"


def test_entry_slugs_rebuilt_from_journal_prevents_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After restart, slugs from resolved orders should still block re-entry."""
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_state.json"
    order = PaperOrder(
        order_id="resolved-order",
        slug="btc-already-traded",
        asset="btc",
        duration_minutes=5,
        window_start_iso=datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc).isoformat(),
        direction="BUY_YES",
        limit_price=0.47,
        size_shares=10.0,
        signal_edge=0.05,
        signal_confidence=0.8,
        created_at_ms=1_000,
        status="RESOLVED",
        pnl=5.3,
        resolution="UP",
        resolution_ts_ms=2_000,
    )
    journal_path.write_text(
        "\n".join([
            json.dumps({"event": "create", "order": {**order.__dict__, "status": "PENDING"}}),
            json.dumps({"event": "fill", "order": {**order.__dict__, "status": "FILLED"}}),
            json.dumps({"event": "resolve", "order": order.__dict__}),
        ]) + "\n",
        encoding="utf-8",
    )
    state_path.write_text(json.dumps({"total_passes": 0}), encoding="utf-8")

    store = PaperTradeStore(journal_path, state_path)
    store.load_state()

    # Verify the slug is tracked even though the order is resolved (not active)
    assert "btc-already-traded" in store.get_all_created_slugs()
    assert store.get_active_orders() == []

    # Engine should refuse to create a new order for this slug
    market = SimpleNamespace(
        asset="btc", duration_minutes=5,
        window_start=datetime(2026, 4, 9, 0, 0, tzinfo=timezone.utc),
    )
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"))
    buf = _make_buffer(market)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.47, poly_ask_at_entry=0.90),
    )
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: 1_000_000)

    asyncio.run(engine.on_entry("btc-already-traded", buf, market))

    # No new order should be created
    assert store.get_active_orders() == []
    assert store.total_signals == 1  # still 1 from the journal, not 2


def test_deferred_entry_processes_when_enough_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When recorder fires early, engine defers and processes in check_fills."""
    market = _make_market()
    ws_ms = int(market.window_start.timestamp() * 1000)
    buf = _make_buffer(market, ask=0.52, bid=0.48)
    store = _make_store(tmp_path)
    engine = PaperTradingEngine(store, StrategyStub("BUY_YES"), entry_time_s=120)

    monkeypatch.setattr(
        paper_trading_engine_module,
        "build_snapshot_from_buffer",
        lambda *_args, **_kwargs: SimpleNamespace(poly_bid_at_entry=0.45, poly_ask_at_entry=0.55),
    )

    # Fire on_entry at 60s — should defer (60 < 120)
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 60_000)
    asyncio.run(engine.on_entry(market.slug, buf, market))
    assert store.get_active_orders() == []
    assert market.slug in engine._deferred_entries

    # check_fills at 90s — still not ready
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 90_000)
    asyncio.run(engine.check_fills(market.slug, buf, market))
    assert store.get_active_orders() == []
    assert market.slug in engine._deferred_entries

    # check_fills at 125s — now ready, should execute entry
    monkeypatch.setattr(paper_trading_engine_module, "_ms_now", lambda: ws_ms + 125_000)
    asyncio.run(engine.check_fills(market.slug, buf, market))
    active = store.get_active_orders()
    assert len(active) == 1
    assert active[0].status == "FILLED"
    assert market.slug not in engine._deferred_entries
