from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from py_clob_client.clob_types import OrderType

from polybot.research.live_trade_store import LiveTradeStore
from polybot.research.live_trading_engine import LiveTradingEngine


class _Strategy:
    asset_allowlist: tuple[str, ...] = ()
    asset_blocklist: tuple[str, ...] = ()

    def get_entry_time(self, duration_minutes: int) -> int:
        return 0

    def generate_signal(self, snap, bias_tracker=None):
        return SimpleNamespace(
            direction="BUY_YES",
            edge=0.25,
            estimated_accuracy=0.80,
            confidence=0.95,
        )


class _Client:
    def __init__(self) -> None:
        self.create_calls = 0
        self.post_calls = 0
        self.last_order_type = None

    def get_ok(self):
        return "OK"

    def get_fee_rate_bps(self, token_id: str) -> int:
        return 300

    def create_market_order(self, args):
        self.create_calls += 1
        return "signed-order"

    def post_order(self, order, orderType=OrderType.GTC):
        self.post_calls += 1
        self.last_order_type = orderType
        return {
            "success": True,
            "status": "MATCHED",
            "orderID": "order-1",
            "makingAmount": "550000",
            "takingAmount": "1000000",
        }


def _store(tmp_path: Path) -> LiveTradeStore:
    store = LiveTradeStore(
        journal_path=tmp_path / "live" / "trades.jsonl",
        state_path=tmp_path / "live" / "state.json",
    )
    store.load_state()
    return store


def _market() -> SimpleNamespace:
    return SimpleNamespace(
        asset="btc",
        duration_minutes=5,
        yes_token_id="yes-token",
        no_token_id="no-token",
        window_start=datetime.now(timezone.utc) - timedelta(minutes=10),
    )


def _snapshot() -> SimpleNamespace:
    return SimpleNamespace(
        poly_ask_at_entry=0.55,
        poly_bid_at_entry=0.45,
        poly_spread_cents=1.0,
    )


def _make_engine(
    tmp_path: Path,
    client: _Client,
    *,
    starting_balance_usd: float = 100.0,
    daily_loss_pct: float = 0.10,
) -> LiveTradingEngine:
    return LiveTradingEngine(
        store=_store(tmp_path),
        strategy=_Strategy(),
        clob_client=client,
        dry_run=False,
        min_order_interval_s=0.0,
        starting_balance_usd=starting_balance_usd,
        daily_loss_pct=daily_loss_pct,
    )


def _patch_valid_snapshot(monkeypatch) -> None:
    monkeypatch.setattr(
        "polybot.research.live_trading_engine.build_snapshot_from_buffer",
        lambda buf, market, entry_time, **kwargs: _snapshot(),
    )


def test_condition_1_daily_loss_limit_blocks_new_submission(tmp_path: Path, monkeypatch) -> None:
    client = _Client()
    engine = _make_engine(tmp_path, client, starting_balance_usd=100.0, daily_loss_pct=0.10)
    _patch_valid_snapshot(monkeypatch)

    engine._daily_pnl = -10.0  # exactly at daily loss limit

    assert engine._is_killed() is True

    asyncio.run(engine.on_entry("kill-loss-1", object(), _market()))

    assert client.create_calls == 0
    assert client.post_calls == 0


def test_condition_2_submission_halt_blocks_new_submission(tmp_path: Path, monkeypatch) -> None:
    client = _Client()
    engine = _make_engine(tmp_path, client)
    _patch_valid_snapshot(monkeypatch)

    engine._halt_new_orders("test halt reason")

    assert engine._is_killed() is True

    asyncio.run(engine.on_entry("kill-halt-1", object(), _market()))

    assert client.create_calls == 0
    assert client.post_calls == 0


def test_condition_3_clock_skip_forward_without_resolutions_does_not_reset(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    client = _Client()
    engine = _make_engine(tmp_path, client, starting_balance_usd=90.0, daily_loss_pct=0.10)

    engine._daily_date = "2026-04-20"
    engine._daily_pnl = -9.99
    engine._resolutions_since_reset = 0

    monkeypatch.setattr("polybot.research.live_trading_engine._utc_today", lambda: "2026-04-21")

    with caplog.at_level(logging.WARNING):
        engine._reset_daily_if_needed()

    assert engine._daily_pnl == -9.99
    assert engine._daily_date == "2026-04-20"
    assert any("possible clock manipulation" in rec.message for rec in caplog.records)

    assert engine._is_killed() is True


def test_condition_4_clock_rollback_does_not_reset_or_bypass_kill_switch(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Regression for Codex T8 finding — `!=` → `>` fix in
    `_reset_daily_if_needed`.

    Before fix: `today != self._daily_date` let backward date jumps
    trigger a reset path that zeroed out daily_pnl, bypassing the
    kill-switch. After fix: `today > self._daily_date` rejects
    backward jumps; explicit `elif today < self._daily_date` branch
    logs a clock-rollback warning and preserves state.
    """
    client = _Client()
    engine = _make_engine(tmp_path, client, starting_balance_usd=100.0, daily_loss_pct=0.10)

    engine._daily_date = "2026-04-21"
    engine._daily_pnl = -10.0
    engine._resolutions_since_reset = 5

    monkeypatch.setattr("polybot.research.live_trading_engine._utc_today", lambda: "2026-04-20")

    with caplog.at_level(logging.WARNING):
        engine._reset_daily_if_needed()

    assert engine._daily_date == "2026-04-21"
    assert engine._daily_pnl == -10.0
    assert engine._resolutions_since_reset == 5
    assert engine._is_killed() is True
    # Rollback path must log a warning so operators see it
    assert any("clock rollback" in rec.message.lower() for rec in caplog.records)
