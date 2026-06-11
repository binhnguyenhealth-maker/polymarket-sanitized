from __future__ import annotations

import importlib

import pytest

from polybot.autotrade.config import ReadOnlyConfigError
from polybot.venues.lighter import LighterReadOnlyAdapter


class FakeOrderApi:
    def order_books(self, **kwargs):
        return {
            "order_books": [
                {
                    "symbol": "BTC",
                    "market_id": 1,
                    "status": "active",
                    "min_quote_amount": "1",
                    "supported_price_decimals": 1,
                    "supported_size_decimals": 4,
                }
            ]
        }

    def order_book_orders(self, market_id, limit, **kwargs):
        assert market_id == 1
        assert limit == 1
        return {
            "bids": [{"price": "100.0", "remaining_base_amount": "2", "transaction_time": 1_700_000_000_000}],
            "asks": [{"price": "101.0", "remaining_base_amount": "3", "transaction_time": 1_700_000_000_000}],
        }

    def account_active_orders(self, account_index, market_id, authorization=None, auth=None, **kwargs):
        assert account_index == 42
        assert authorization == "Bearer ro-token"
        assert auth == "Bearer ro-token"
        return {
            "orders": [
                {
                    "order_id": "ord-1",
                    "market_index": 1,
                    "side": "buy",
                    "price": "100",
                    "initial_base_amount": "1.5",
                    "remaining_base_amount": "0.5",
                    "status": "open",
                    "type": "limit",
                    "reduce_only": False,
                    "created_at": 1_700_000_000_000,
                }
            ]
        }

    def trades(self, account_index, authorization=None, auth=None, **kwargs):
        assert account_index == 42
        return {
            "trades": [
                {
                    "trade_id": 9,
                    "market_id": 1,
                    "size": "0.1",
                    "price": "100",
                    "bid_account_id": 42,
                    "ask_account_id": 2,
                    "is_maker_ask": True,
                    "taker_fee": 0,
                    "maker_fee": 0,
                    "timestamp": 1_700_000_000_000,
                }
            ]
        }


class FakeAccountApi:
    def account(self, by, value, **kwargs):
        assert by == "index"
        assert value == "42"
        return {
            "accounts": [
                {
                    "account_index": 42,
                    "available_balance": "90",
                    "total_asset_value": "100",
                    "pending_order_count": 1,
                    "transaction_time": 1_700_000_000_000,
                    "positions": [
                        {
                            "symbol": "BTC",
                            "sign": 1,
                            "position": "0.2",
                            "position_value": "20",
                            "avg_entry_price": "99",
                            "liquidation_price": "50",
                            "unrealized_pnl": "1.5",
                            "margin_mode": 1,
                        }
                    ],
                }
            ]
        }


class FakeFundingApi:
    def funding_rates(self, **kwargs):
        return {"funding_rates": [{"symbol": "BTC", "market_id": 1, "rate": 0.0001}]}


def _adapter() -> LighterReadOnlyAdapter:
    return LighterReadOnlyAdapter(
        account_index=42,
        read_only_token="ro-token",
        order_api=FakeOrderApi(),
        account_api=FakeAccountApi(),
        funding_api=FakeFundingApi(),
    )


def test_lighter_readonly_adapter_requires_token() -> None:
    with pytest.raises(ReadOnlyConfigError, match="LIGHTER_READ_ONLY_TOKEN"):
        LighterReadOnlyAdapter(
            account_index=42,
            read_only_token=None,
            order_api=FakeOrderApi(),
            account_api=FakeAccountApi(),
            funding_api=FakeFundingApi(),
        )


def test_lighter_readonly_adapter_has_no_write_or_signer_surface() -> None:
    module = importlib.import_module("polybot.venues.lighter")
    for name in [
        "SignerClient",
        "submit_order",
        "cancel_order",
        "cancel_all",
        "withdraw",
        "transfer",
        "create_api_key",
    ]:
        assert not hasattr(module, name)
        assert not hasattr(LighterReadOnlyAdapter, name)


def test_lighter_readonly_adapter_normalizes_markets_account_positions_and_cross_margin() -> None:
    adapter = _adapter()

    markets = adapter.load_markets()
    account = adapter.get_account_snapshot()
    positions = adapter.get_positions()

    assert markets[0].symbol == "BTC"
    assert markets[0].price_tick == 0.1
    assert markets[0].size_step == 0.0001
    assert account.account_value_usd == 100.0
    assert account.maintenance_margin_requirement_usd is None
    assert account.margin_mode == "cross"
    assert account.cross_margin_enabled is True
    assert positions[0].symbol == "BTC"
    assert positions[0].side == "long"
    assert positions[0].cross_margin_enabled is True
    assert positions[0].maintenance_margin_requirement_usd is None


def test_lighter_readonly_adapter_normalizes_orderbook_funding_orders_and_fills() -> None:
    adapter = _adapter()
    adapter.load_markets()

    top = adapter.get_orderbook_top("BTC")
    funding = adapter.get_funding("BTC")
    orders = adapter.get_open_orders(symbols=("BTC",))
    fills = adapter.get_recent_fills()

    assert top.best_bid == 100.0
    assert top.best_ask == 101.0
    assert top.spread_bps is not None
    assert funding.funding_rate == 0.0001
    assert orders[0].order_id == "ord-1"
    assert orders[0].side == "buy"
    assert fills[0].fill_id == "9"
    assert fills[0].side == "buy"
    assert fills[0].liquidity == "taker"
