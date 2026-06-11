from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from polybot.__main__ import main
from polybot.venues.models import (
    AccountSnapshot,
    FillSnapshot,
    FundingSnapshot,
    OpenOrderSnapshot,
    OrderBookTop,
    PositionSnapshot,
    VenueMarket,
)


class FakeAdapter:
    @classmethod
    def from_config(cls, config):
        assert config.lighter_read_only_token == "fake-token"
        return cls()

    def load_markets(self):
        return [VenueMarket(venue="lighter", symbol="BTC", market_id=1)]

    def get_account_snapshot(self):
        return AccountSnapshot(
            venue="lighter",
            account_index=1,
            equity_usd=100.0,
            free_collateral_usd=100.0,
            margin_used_usd=None,
            unrealized_pnl_usd=None,
            realized_pnl_today_usd=None,
            positions_count=0,
            open_orders_count=0,
            event_time_ms=None,
            received_at_ms=1,
        )

    def get_positions(self):
        return [
            PositionSnapshot(
                venue="lighter",
                symbol="BTC",
                side="long",
                size=0.1,
                notional_usd=10.0,
                entry_price=100.0,
                mark_price=None,
                liquidation_price=None,
                unrealized_pnl_usd=None,
                leverage=None,
                updated_at_ms=None,
            )
        ]

    def get_open_orders(self, symbols=None):
        return [
            OpenOrderSnapshot(
                venue="lighter",
                order_id="ord",
                symbol="BTC",
                side="buy",
                price=100.0,
                size=1.0,
                remaining_size=1.0,
                status="open",
                order_type="limit",
                reduce_only=False,
                event_time_ms=None,
                received_at_ms=1,
            )
        ]

    def get_recent_fills(self, since_ms=None):
        return [
            FillSnapshot(
                venue="lighter",
                fill_id="fill",
                order_id="ord",
                symbol="BTC",
                side="buy",
                price=100.0,
                size=1.0,
                fee_usd=0.0,
                liquidity="maker",
                event_time_ms=None,
                received_at_ms=1,
            )
        ]

    def get_funding(self, symbol):
        return FundingSnapshot(
            venue="lighter",
            symbol=symbol,
            market_id=1,
            funding_rate=0.0,
            event_time_ms=None,
            received_at_ms=1,
        )

    def get_orderbook_top(self, symbol):
        return OrderBookTop(
            venue="lighter",
            symbol=symbol,
            best_bid=99.0,
            best_ask=100.0,
            bid_size=1.0,
            ask_size=1.0,
            spread_bps=100.0,
            event_time_ms=None,
            received_at_ms=1,
        )


def test_autotrade_scan_cli_writes_mocked_journals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "autotrade"
    monkeypatch.setenv("LIGHTER_READ_ONLY_TOKEN", "fake-token")
    monkeypatch.setenv("LIGHTER_ACCOUNT_INDEX", "1")
    monkeypatch.setattr("polybot.autotrade.runner.LighterReadOnlyAdapter", FakeAdapter)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "polybot",
            "autotrade-scan",
            "--venue",
            "lighter",
            "--symbols",
            "BTC",
            "--data-dir",
            str(data_dir),
            "--once",
        ],
    )

    main()

    output = capsys.readouterr().out
    assert "autotrade scan complete venue=lighter" in output
    assert "fake-token" not in output
    market_path = data_dir / "lighter_market_snapshots.jsonl"
    orderbook_path = data_dir / "lighter_orderbook_top.jsonl"
    assert market_path.exists()
    assert orderbook_path.exists()
    market_event = json.loads(market_path.read_text(encoding="utf-8").splitlines()[0])
    assert market_event["event_type"] == "market_snapshot"
    assert market_event["payload"]["symbol"] == "BTC"


def test_autotrade_scan_cli_missing_config_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("LIGHTER_READ_ONLY_TOKEN", raising=False)
    monkeypatch.delenv("LIGHTER_ACCOUNT_INDEX", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "polybot",
            "autotrade-scan",
            "--venue",
            "lighter",
            "--data-dir",
            str(tmp_path / "autotrade"),
            "--once",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 2
    assert "read-only config error" in capsys.readouterr().err
