from __future__ import annotations

import time

from fastapi.testclient import TestClient

from polybot.dashboard import lighter_dashboard as dash


class FakeLighterClient:
    fail_recent_trades = False

    def order_book_details(self, *, market_id=None, filter_="all"):
        perp = {
            "symbol": "BTC",
            "market_id": 1,
            "market_type": "perp",
            "status": "active",
            "last_trade_price": 100.0,
            "daily_trades_count": 12,
            "daily_base_token_volume": 20,
            "daily_quote_token_volume": 2000,
            "daily_price_low": 90,
            "daily_price_high": 105,
            "daily_price_change": 2.5,
            "open_interest": 3,
            "price_decimals": 1,
            "size_decimals": 4,
            "default_initial_margin_fraction": 500,
            "min_initial_margin_fraction": 200,
            "maintenance_margin_fraction": 120,
            "market_config": {
                "hidden": False,
                "insurance_fund_account_index": 99,
            },
        }
        spot = {
            "symbol": "ETH/USDC",
            "market_id": 2048,
            "market_type": "spot",
            "status": "active",
            "last_trade_price": 10.0,
            "daily_trades_count": 4,
            "daily_base_token_volume": 8,
            "daily_quote_token_volume": 80,
            "daily_price_low": 9,
            "daily_price_high": 11,
            "daily_price_change": -1.0,
            "price_decimals": 2,
            "size_decimals": 3,
        }
        if market_id == 2048:
            return {"code": 200, "order_book_details": [], "spot_order_book_details": [spot]}
        return {"code": 200, "order_book_details": [perp], "spot_order_book_details": [spot] if market_id is None else []}

    def order_book_orders(self, market_id: int, *, limit: int = 100):
        return {
            "code": 200,
            "total_bids": 2,
            "total_asks": 2,
            "bids": [
                {"price": "99.5", "remaining_base_amount": "2", "owner_account_index": 99},
                {"price": "99.0", "remaining_base_amount": "1", "owner_account_index": 12},
            ],
            "asks": [
                {"price": "100.5", "remaining_base_amount": "1", "owner_account_index": 99},
                {"price": "101.0", "remaining_base_amount": "1", "owner_account_index": 12},
            ],
        }

    def recent_trades(self, market_id: int, *, limit: int = 100):
        if self.fail_recent_trades:
            raise dash.LighterPublicDataError("Too Many Requests!")
        return {
            "code": 200,
            "trades": [
                {
                    "trade_id": 1,
                    "timestamp": 1779300000000,
                    "price": "100",
                    "size": "1",
                    "usd_amount": "100",
                    "is_maker_ask": True,
                    "ask_account_id": 4,
                    "bid_account_id": 5,
                    "type": "trade",
                },
                {
                    "trade_id": 2,
                    "timestamp": 1779300060000,
                    "price": "99",
                    "size": "3",
                    "usd_amount": "297",
                    "is_maker_ask": False,
                    "ask_account_id": 6,
                    "bid_account_id": 7,
                    "type": "trade",
                },
            ],
        }

    def funding_rates(self):
        return {"code": 200, "funding_rates": [{"market_id": 1, "symbol": "BTC", "exchange": "lighter", "rate": 0.0001}]}

    def fundings(self, market_id: int, *, resolution: str = "1h", count_back: int = 72):
        return {
            "code": 200,
            "resolution": resolution,
            "fundings": [
                {"timestamp": 1779300000, "value": "0.01", "rate": "0.0001", "direction": "long"},
                {"timestamp": 1779303600, "value": "0.02", "rate": "0.0002", "direction": "short"},
            ],
        }

    def public_pools_metadata(self, *, filter_="all", index=281474976710655, limit=25):
        return {
            "code": 200,
            "public_pools": [
                {
                    "account_index": 281474976710654,
                    "name": "Lighter Liquidity Provider (LLP)",
                    "account_type": 3,
                    "status": 0,
                    "annual_percentage_yield": 11.5,
                    "sharpe_ratio": 4.2,
                    "operator_fee": "0.0000",
                    "total_asset_value": "1000000",
                    "total_spot_value": "0",
                    "total_perps_value": "1000000",
                    "assets": [{"symbol": "USDC"}],
                }
            ],
        }

    def synthetic_spot_info(self, symbol: str):
        return {
            "code": 200,
            "symbol": "EMM6",
            "source": "pythlazer",
            "bps_per_day": 0.93,
            "expiry_time_ms": 1781812800000,
            "spot_close_ms": 1779393600000,
        }

    def candles(self, market_id: int, *, resolution: str = "1h", count_back: int = 168):
        return {
            "code": 200,
            "r": resolution,
            "c": [
                {"t": 1779300000000, "o": 99, "h": 101, "l": 98, "c": 100, "v": 1, "V": 100},
                {"t": 1779303600000, "o": 100, "h": 102, "l": 99, "c": 101, "v": 2, "V": 202},
            ],
        }

    def account_positions(self, account_index: int):
        positions = {
            6: {
                "positions": {
                    "1": {
                        "market_index": 1,
                        "side": "short",
                        "size": "-2",
                        "entry_price": "101",
                        "pnl": "4.5",
                    }
                }
            },
            99: {
                "positions": {
                    "1": {
                        "market_index": 1,
                        "side": "long",
                        "size": "1",
                        "entry_price": "98",
                        "pnl": "2.0",
                    }
                }
            },
        }
        return positions.get(account_index, {"positions": {}})


def _install_fake_client(monkeypatch):
    monkeypatch.setattr(dash, "_client", FakeLighterClient())
    monkeypatch.setattr(dash, "_cache", {})


def test_markets_endpoint_discovers_perp_and_spot_tickers(monkeypatch):
    _install_fake_client(monkeypatch)
    body = TestClient(dash.app).get("/api/lighter/markets").json()

    assert body["counts"]["total"] == 2
    assert body["counts"]["perp"] == 1
    assert body["counts"]["spot"] == 1
    assert [row["symbol"] for row in body["markets"]] == ["BTC", "ETH/USDC"]


def test_snapshot_endpoint_returns_positioning_and_depth(monkeypatch):
    _install_fake_client(monkeypatch)
    body = TestClient(dash.app).get("/api/lighter/snapshot?symbol=BTC").json()

    assert body["market"]["symbol"] == "BTC"
    assert body["book"]["spread_bps"] > 0
    assert body["trades"]["net_taker_buy_usd"] == -197.0
    assert body["trades"]["top_takers"][0]["account"] == 6
    assert body["trades"]["top_takers"][0]["net_buy_usd"] == -297.0
    assert body["funding"]["rate"] == 0.0001
    assert body["positioning"]["label"] in {"bearish flow", "mixed"}
    assert body["candles"]["rows"][0]["c"] == 100.0
    assert body["advanced"]["funding_history"]["summary"]["latest_rate"] == 0.0002
    assert body["advanced"]["public_pools"]["top_pool"]["name"] == "Lighter Liquidity Provider (LLP)"


def test_snapshot_reuses_stale_trades_after_rate_limit(monkeypatch):
    _install_fake_client(monkeypatch)
    payload = dash._snapshot_payload("BTC", None, "1h")
    assert payload["trades"]["count"] == 2

    dash._client.fail_recent_trades = True
    raw = dash._cache["recent-trades:1"][1]
    dash._cache["recent-trades:1"] = (time.time() - dash.SNAPSHOT_TTL_S - 1, raw)

    payload = dash._snapshot_payload("BTC", None, "1h")

    assert payload["trades"]["count"] == 2
    assert any("using cached trades" in error for error in payload["errors"])


def test_traders_endpoint_enriches_recent_accounts_with_positions(monkeypatch):
    _install_fake_client(monkeypatch)
    body = TestClient(dash.app).get("/api/lighter/traders?symbol=BTC").json()

    assert body["market"]["symbol"] == "BTC"
    assert body["coverage"]["accounts_returned"] > 0
    account_6 = next(row for row in body["rows"] if row["account"] == 6)
    assert account_6["position"]["side"] == "short"
    assert account_6["position"]["position_value_usd"] == 200.0
    assert account_6["net_flow_usd"] == -297.0


def test_liquidation_payload_clusters_public_trade_liquidations():
    body = dash._liquidation_payload(
        {
            "rows": [
                {"type": "liquidation", "side": "sell", "price": 100.0, "size": 1.0, "usd_amount": 100.0},
                {"type": "deleverage", "side": "buy", "price": 102.0, "size": 2.0, "usd_amount": 204.0},
                {"type": "trade", "side": "buy", "price": 101.0, "size": 1.0, "usd_amount": 101.0},
            ]
        }
    )

    assert body["count"] == 2
    assert body["notional_usd"] == 304.0
    assert body["long_liq_usd"] == 100.0
    assert body["short_liq_usd"] == 204.0
    assert body["clusters"]


def test_dashboard_html_has_all_ticker_controls() -> None:
    html = TestClient(dash.app).get("/").text

    assert "Search all tickers" in html
    assert "LIGHTERDASH" in html
    assert 'id="tape"' in html
    assert 'id="market-matrix"' in html
    assert 'id="takers"' in html
    assert 'id="trader-rows"' in html
    assert 'id="liquidation-rows"' in html
    assert 'id="liquidation-empty"' in html
    assert 'id="tab-count-liquidations"' in html
    assert 'id="funding-history-rows"' in html
    assert 'id="pool-rows"' in html
    assert 'id="rwa-grid"' in html
    assert "/api/lighter/traders" in html
    assert "/api/lighter/markets" in html
    assert "wss://mainnet.zklighter.elliot.ai/stream?readonly=true" in html
