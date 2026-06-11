"""Read-only Lighter positioning terminal.

This app is intentionally public-data only. It does not read account keys,
place orders, cancel orders, transfer funds, or call private account routes.

Run:
    PYTHONPATH=src python3 -m polybot.dashboard.lighter_dashboard --port 8061
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response


LIGHTER_BASE_URL = "https://mainnet.zklighter.elliot.ai"
EXPLORER_BASE_URL = "https://explorer.elliot.ai"
DEFAULT_ORDERBOOK_LIMIT = 100
DEFAULT_TRADE_LIMIT = 100
MAX_TRADER_ACCOUNTS = 12
MARKETS_TTL_S = 20.0
SNAPSHOT_TTL_S = 5.0
SNAPSHOT_STALE_TTL_S = 120.0
TRADERS_TTL_S = 30.0
EXPLORER_POSITIONS_TTL_S = 45.0
EXPLORER_POSITIONS_STALE_TTL_S = 300.0
FUNDING_TTL_S = 15.0
CANDLES_TTL_S = 30.0
FUNDING_HISTORY_TTL_S = 60.0
PUBLIC_POOLS_TTL_S = 120.0
RWA_INFO_TTL_S = 300.0
PUBLIC_POOL_CURSOR = 281474976710655
RWA_SYMBOL_HINTS = {
    "US500",
    "SPX",
    "SPY",
    "QQQ",
    "NVDA",
    "AAPL",
    "TSLA",
    "META",
    "MSFT",
    "GOOGL",
    "AMZN",
    "XAU",
    "XAG",
    "WTI",
    "BRENTOIL",
    "SILVER",
    "GOLD",
    "SPACEX",
}


app = FastAPI(title="Lighter Positioning Terminal")


class LighterPublicDataError(RuntimeError):
    """Raised when a public Lighter endpoint cannot be read or normalized."""


@dataclass(slots=True)
class LighterPublicClient:
    base_url: str = LIGHTER_BASE_URL
    explorer_base_url: str = EXPLORER_BASE_URL
    timeout_s: float = 15.0

    def _get_json_from_base(
        self,
        base_url: str,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        query = ""
        if params:
            encoded = urllib.parse.urlencode(
                {key: value for key, value in params.items() if value is not None}
            )
            query = f"?{encoded}" if encoded else ""
        url = f"{base_url}{path}{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "polybot-lighter-dashboard/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001 - caller surfaces endpoint failure.
            raise LighterPublicDataError(f"lighter request failed: {path}: {exc}") from exc
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LighterPublicDataError(f"lighter returned non-json response: {path}") from exc
        code = payload.get("code")
        if code not in (None, 0, 200):
            raise LighterPublicDataError(
                f"lighter returned code={code}: {payload.get('message') or path}"
            )
        return payload

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._get_json_from_base(self.base_url, path, params)

    def _get_explorer_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._get_json_from_base(self.explorer_base_url, path, params)

    def order_book_details(self, *, market_id: int | None = None, filter_: str = "all") -> dict[str, Any]:
        return self._get_json(
            "/api/v1/orderBookDetails",
            {"market_id": market_id, "filter": filter_},
        )

    def order_book_orders(self, market_id: int, *, limit: int = DEFAULT_ORDERBOOK_LIMIT) -> dict[str, Any]:
        return self._get_json(
            "/api/v1/orderBookOrders",
            {"market_id": market_id, "limit": limit},
        )

    def recent_trades(self, market_id: int, *, limit: int = DEFAULT_TRADE_LIMIT) -> dict[str, Any]:
        return self._get_json(
            "/api/v1/recentTrades",
            {"market_id": market_id, "limit": limit},
        )

    def funding_rates(self) -> dict[str, Any]:
        return self._get_json("/api/v1/funding-rates")

    def fundings(
        self,
        market_id: int,
        *,
        resolution: str = "1h",
        count_back: int = 72,
    ) -> dict[str, Any]:
        end_ms = int(time.time() * 1000)
        lookback_ms = {
            "1h": max(count_back, 24) * 60 * 60 * 1000,
            "1d": max(count_back, 7) * 24 * 60 * 60 * 1000,
        }.get(resolution, max(count_back, 24) * 60 * 60 * 1000)
        return self._get_json(
            "/api/v1/fundings",
            {
                "market_id": market_id,
                "resolution": resolution,
                "start_timestamp": end_ms - lookback_ms,
                "end_timestamp": end_ms,
                "count_back": count_back,
            },
        )

    def public_pools_metadata(
        self,
        *,
        filter_: str = "all",
        index: int = PUBLIC_POOL_CURSOR,
        limit: int = 25,
    ) -> dict[str, Any]:
        return self._get_json(
            "/api/v1/publicPoolsMetadata",
            {"filter": filter_, "index": index, "limit": limit},
        )

    def synthetic_spot_info(self, symbol: str) -> dict[str, Any]:
        return self._get_json("/api/v1/syntheticSpotInfo", {"symbol": symbol})

    def account_positions(self, account_index: int) -> dict[str, Any]:
        return self._get_explorer_json(f"/api/accounts/{account_index}/positions")

    def candles(
        self,
        market_id: int,
        *,
        resolution: str = "1h",
        count_back: int = 168,
    ) -> dict[str, Any]:
        end_ms = int(time.time() * 1000)
        lookback_ms = {
            "1h": max(count_back, 24) * 60 * 60 * 1000,
            "1d": max(count_back, 7) * 24 * 60 * 60 * 1000,
        }.get(resolution, max(count_back, 24) * 60 * 60 * 1000)
        return self._get_json(
            "/api/v1/candles",
            {
                "market_id": market_id,
                "resolution": resolution,
                "start_timestamp": end_ms - lookback_ms,
                "end_timestamp": end_ms,
                "count_back": count_back,
                "set_timestamp_to_end": "true",
            },
        )


_client = LighterPublicClient()
_cache: dict[str, tuple[float, Any]] = {}


def _cached(key: str, ttl_s: float, fn: Callable[[], Any]) -> Any:
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] <= ttl_s:
        return hit[1]
    value = fn()
    _cache[key] = (now, value)
    return value


def _cached_or_stale(
    key: str,
    ttl_s: float,
    stale_ttl_s: float,
    fn: Callable[[], Any],
) -> tuple[Any, str | None]:
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] <= ttl_s:
        return hit[1], None
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - caller decides how to surface stale data.
        if hit and now - hit[0] <= stale_ttl_s:
            return hit[1], str(exc)
        raise
    _cache[key] = (now, value)
    return value, None


def _float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def _iso_ms(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    raw = int(ms)
    if raw > 10_000_000_000_000:
        raw = raw // 1000
    if raw < 10_000_000_000:
        raw *= 1000
    return datetime.fromtimestamp(raw / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _market_rows(details: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_key in ("order_book_details", "spot_order_book_details"):
        for item in details.get(source_key) or []:
            symbol = str(item.get("symbol") or "").upper()
            market_id = _int(item.get("market_id"))
            if not symbol or market_id is None:
                continue
            last_price = _float(item.get("last_trade_price"))
            quote_volume = _float(item.get("daily_quote_token_volume"))
            base_volume = _float(item.get("daily_base_token_volume"))
            open_interest = _float(item.get("open_interest"))
            oi_usd = open_interest * last_price if open_interest is not None and last_price else None
            market_type = str(item.get("market_type") or ("spot" if source_key.startswith("spot") else "perp"))
            config = item.get("market_config") if isinstance(item.get("market_config"), dict) else {}
            rows.append(
                {
                    "symbol": symbol,
                    "market_id": market_id,
                    "market_type": market_type,
                    "status": str(item.get("status") or "unknown"),
                    "hidden": bool(config.get("hidden", False)),
                    "last_trade_price": last_price,
                    "daily_price_change_pct": _float(item.get("daily_price_change")),
                    "daily_quote_volume": quote_volume,
                    "daily_base_volume": base_volume,
                    "daily_trades_count": _int(item.get("daily_trades_count")),
                    "daily_low": _float(item.get("daily_price_low")),
                    "daily_high": _float(item.get("daily_price_high")),
                    "open_interest": open_interest,
                    "open_interest_usd": _round(oi_usd, 2),
                    "min_quote_amount": _float(item.get("min_quote_amount")),
                    "min_base_amount": _float(item.get("min_base_amount")),
                    "price_decimals": _int(item.get("price_decimals") or item.get("supported_price_decimals")),
                    "size_decimals": _int(item.get("size_decimals") or item.get("supported_size_decimals")),
                    "default_initial_margin_bps": _int(item.get("default_initial_margin_fraction")),
                    "min_initial_margin_bps": _int(item.get("min_initial_margin_fraction")),
                    "maintenance_margin_bps": _int(item.get("maintenance_margin_fraction")),
                    "insurance_fund_account_index": _int(config.get("insurance_fund_account_index")),
                }
            )
    rows.sort(
        key=lambda row: (
            row["status"] != "active",
            row["hidden"],
            row["market_type"] != "perp",
            -(row.get("daily_quote_volume") or 0.0),
            row["symbol"],
        )
    )
    return rows


def _markets_payload() -> dict[str, Any]:
    details = _cached(
        "order-book-details:all",
        MARKETS_TTL_S,
        lambda: _client.order_book_details(filter_="all"),
    )
    markets = _market_rows(details)
    _attach_market_signals(markets)
    return {
        "as_of_ms": int(time.time() * 1000),
        "as_of_utc": _iso_ms(int(time.time() * 1000)),
        "base_url": LIGHTER_BASE_URL,
        "markets": markets,
        "counts": {
            "total": len(markets),
            "active": sum(1 for row in markets if row["status"] == "active"),
            "inactive": sum(1 for row in markets if row["status"] != "active"),
            "perp": sum(1 for row in markets if row["market_type"] == "perp"),
            "spot": sum(1 for row in markets if row["market_type"] == "spot"),
            "hidden": sum(1 for row in markets if row["hidden"]),
        },
    }


def _attach_market_signals(markets: list[dict[str, Any]]) -> None:
    funding_by_market: dict[int, float] = {}
    try:
        rates = _cached("funding-rates", FUNDING_TTL_S, lambda: _client.funding_rates())
        for item in rates.get("funding_rates") or []:
            market_id = _int(item.get("market_id"))
            rate = _float(item.get("rate"))
            if market_id is not None and rate is not None:
                funding_by_market[market_id] = rate
    except Exception:  # noqa: BLE001 - scanner should still render without funding.
        funding_by_market = {}

    for row in markets:
        funding_rate = funding_by_market.get(int(row["market_id"]))
        row["funding_rate"] = funding_rate
        volume = row.get("daily_quote_volume") or 0.0
        oi = row.get("open_interest_usd") or 0.0
        oi_volume_ratio = oi / volume if volume else None
        row["oi_volume_ratio"] = _round(oi_volume_ratio, 4)

        change = row.get("daily_price_change_pct") or 0.0
        funding_pressure = 0.0 if funding_rate is None else max(-45.0, min(45.0, funding_rate * 100_000))
        momentum_pressure = max(-25.0, min(25.0, change * 1.5))
        crowding_pressure = 0.0
        if oi_volume_ratio is not None:
            if oi_volume_ratio > 1.5:
                crowding_pressure = 15.0
            elif oi_volume_ratio < 0.15:
                crowding_pressure = -8.0
        score = funding_pressure + momentum_pressure + crowding_pressure
        if funding_rate is not None and funding_rate > 0.0005 and (oi_volume_ratio or 0) > 0.5:
            label = "long crowded"
        elif funding_rate is not None and funding_rate < -0.0005 and (oi_volume_ratio or 0) > 0.5:
            label = "short crowded"
        elif score >= 25:
            label = "bullish pressure"
        elif score <= -25:
            label = "bearish pressure"
        elif volume and oi_volume_ratio is not None and oi_volume_ratio < 0.15:
            label = "fast turnover"
        else:
            label = "mixed"
        row["scanner_score"] = _round(score, 1)
        row["scanner_label"] = label


def _resolve_market(symbol: str | None, market_id: int | None) -> dict[str, Any]:
    markets = _markets_payload()["markets"]
    if market_id is not None:
        for market in markets:
            if market["market_id"] == market_id:
                return market
    requested = str(symbol or "").strip().upper()
    if requested:
        for market in markets:
            if market["symbol"] == requested:
                return market
        for market in markets:
            if market["symbol"].replace("/", "") == requested.replace("/", ""):
                return market
    active = [row for row in markets if row["status"] == "active" and not row["hidden"]]
    if active:
        return active[0]
    if markets:
        return markets[0]
    raise LighterPublicDataError("no Lighter markets returned by orderBookDetails")


def _level_rows(levels: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in levels:
        price = _float(item.get("price"))
        size = _float(item.get("remaining_base_amount") or item.get("size"))
        if price is None or size is None:
            continue
        rows.append(
            {
                "side": side,
                "price": price,
                "size": size,
                "notional_usd": _round(price * size, 2),
                "owner_account_index": _int(item.get("owner_account_index")),
                "order_id": str(item.get("order_id") or item.get("order_index") or ""),
            }
        )
    rows.sort(key=lambda row: row["price"], reverse=(side == "bid"))
    return rows


def _aggregate_price_levels(rows: list[dict[str, Any]], limit: int = 25) -> list[dict[str, Any]]:
    by_price: dict[float, dict[str, Any]] = {}
    for row in rows:
        price = row["price"]
        slot = by_price.setdefault(
            price,
            {"price": price, "size": 0.0, "notional_usd": 0.0, "orders": 0},
        )
        slot["size"] += row["size"]
        slot["notional_usd"] += row["notional_usd"] or 0.0
        slot["orders"] += 1
    ordered = sorted(by_price.values(), key=lambda row: row["price"], reverse=rows[:1] and rows[0]["side"] == "bid")
    return [
        {
            "price": row["price"],
            "size": _round(row["size"], 8),
            "notional_usd": _round(row["notional_usd"], 2),
            "orders": row["orders"],
        }
        for row in ordered[:limit]
    ]


def _book_payload(raw: dict[str, Any], market: dict[str, Any]) -> dict[str, Any]:
    bids = _level_rows(raw.get("bids") or [], "bid")
    asks = _level_rows(raw.get("asks") or [], "ask")
    best_bid = bids[0] if bids else None
    best_ask = asks[0] if asks else None
    bid_price = best_bid["price"] if best_bid else None
    ask_price = best_ask["price"] if best_ask else None
    mid = (bid_price + ask_price) / 2 if bid_price is not None and ask_price is not None else None
    spread = ask_price - bid_price if bid_price is not None and ask_price is not None else None
    spread_bps = spread / mid * 10_000 if mid and spread is not None else None
    bands = []
    for bps in (5, 10, 25, 50, 100):
        if not mid:
            bands.append({"bps": bps, "bid_notional_usd": 0, "ask_notional_usd": 0, "imbalance": None})
            continue
        width = mid * bps / 10_000
        band_bids = [row for row in bids if mid - row["price"] <= width]
        band_asks = [row for row in asks if row["price"] - mid <= width]
        bid_notional = sum(row["notional_usd"] or 0.0 for row in band_bids)
        ask_notional = sum(row["notional_usd"] or 0.0 for row in band_asks)
        total = bid_notional + ask_notional
        bands.append(
            {
                "bps": bps,
                "bid_notional_usd": _round(bid_notional, 2),
                "ask_notional_usd": _round(ask_notional, 2),
                "bid_orders": len(band_bids),
                "ask_orders": len(band_asks),
                "imbalance": _round((bid_notional - ask_notional) / total, 4) if total else None,
            }
        )
    insurance = market.get("insurance_fund_account_index")
    owner_share: dict[str, Any] = {}
    for side, rows in (("bid", bids), ("ask", asks)):
        total_notional = sum(row["notional_usd"] or 0.0 for row in rows)
        owner_notional = sum(
            row["notional_usd"] or 0.0
            for row in rows
            if insurance is not None and row.get("owner_account_index") == insurance
        )
        owner_share[side] = {
            "notional_usd": _round(owner_notional, 2),
            "total_notional_usd": _round(total_notional, 2),
            "share": _round(owner_notional / total_notional, 4) if total_notional else None,
        }
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": _round(mid, 8),
        "spread": _round(spread, 8),
        "spread_bps": _round(spread_bps, 4),
        "total_bids_returned": _int(raw.get("total_bids")) or len(bids),
        "total_asks_returned": _int(raw.get("total_asks")) or len(asks),
        "bids": _aggregate_price_levels(bids),
        "asks": _aggregate_price_levels(asks),
        "depth_bands": bands,
        "insurance_owner_share": owner_share,
    }


def _trade_side(trade: dict[str, Any]) -> str:
    # If the resting maker was the ask, the active taker lifted the ask.
    return "buy" if bool(trade.get("is_maker_ask")) else "sell"


def _trade_payload(raw: dict[str, Any]) -> dict[str, Any]:
    rows = []
    taker_accounts: dict[int, dict[str, Any]] = {}
    maker_accounts: dict[int, dict[str, Any]] = {}
    for item in raw.get("trades") or []:
        price = _float(item.get("price"))
        size = _float(item.get("size"))
        usd = _float(item.get("usd_amount"))
        if price is None or size is None:
            continue
        side = _trade_side(item)
        taker_account = item.get("bid_account_id") if side == "buy" else item.get("ask_account_id")
        maker_account = item.get("ask_account_id") if side == "buy" else item.get("bid_account_id")
        usd_amount = usd if usd is not None else price * size
        taker_account_int = _int(taker_account)
        maker_account_int = _int(maker_account)
        if taker_account_int is not None:
            slot = taker_accounts.setdefault(
                taker_account_int,
                {"account": taker_account_int, "trades": 0, "notional_usd": 0.0, "buy_usd": 0.0, "sell_usd": 0.0},
            )
            slot["trades"] += 1
            slot["notional_usd"] += usd_amount
            slot["buy_usd" if side == "buy" else "sell_usd"] += usd_amount
        if maker_account_int is not None:
            slot = maker_accounts.setdefault(
                maker_account_int,
                {"account": maker_account_int, "trades": 0, "notional_usd": 0.0},
            )
            slot["trades"] += 1
            slot["notional_usd"] += usd_amount
        rows.append(
            {
                "trade_id": str(item.get("trade_id_str") or item.get("trade_id") or ""),
                "type": str(item.get("type") or "trade"),
                "timestamp_ms": _int(item.get("timestamp")),
                "time_utc": _iso_ms(_int(item.get("timestamp"))),
                "side": side,
                "price": price,
                "size": size,
                "usd_amount": usd_amount,
                "taker_account": taker_account_int,
                "maker_account": maker_account_int,
            }
        )
    rows.sort(key=lambda row: row.get("timestamp_ms") or 0, reverse=True)
    chronological = list(reversed(rows))
    total = sum(row["usd_amount"] or 0.0 for row in rows)
    buy = sum(row["usd_amount"] or 0.0 for row in rows if row["side"] == "buy")
    sell = sum(row["usd_amount"] or 0.0 for row in rows if row["side"] == "sell")
    base = sum(row["size"] or 0.0 for row in rows)
    price_change = None
    if len(chronological) >= 2:
        price_change = chronological[-1]["price"] - chronological[0]["price"]
    return {
        "count": len(rows),
        "window_start_utc": chronological[0]["time_utc"] if chronological else None,
        "window_end_utc": chronological[-1]["time_utc"] if chronological else None,
        "base_volume": _round(base, 8),
        "notional_usd": _round(total, 2),
        "vwap": _round(total / base, 8) if base else None,
        "taker_buy_notional_usd": _round(buy, 2),
        "taker_sell_notional_usd": _round(sell, 2),
        "net_taker_buy_usd": _round(buy - sell, 2),
        "taker_buy_share": _round(buy / total, 4) if total else None,
        "price_change": _round(price_change, 8),
        "liquidation_count": sum(1 for row in rows if row["type"] == "liquidation"),
        "top_takers": [
            {
                "account": item["account"],
                "trades": item["trades"],
                "notional_usd": _round(item["notional_usd"], 2),
                "net_buy_usd": _round(item["buy_usd"] - item["sell_usd"], 2),
            }
            for item in sorted(taker_accounts.values(), key=lambda row: row["notional_usd"], reverse=True)[:8]
        ],
        "top_makers": [
            {
                "account": item["account"],
                "trades": item["trades"],
                "notional_usd": _round(item["notional_usd"], 2),
            }
            for item in sorted(maker_accounts.values(), key=lambda row: row["notional_usd"], reverse=True)[:8]
        ],
        "largest": sorted(rows, key=lambda row: row["usd_amount"] or 0.0, reverse=True)[:10],
        "rows": rows[:100],
    }


def _liquidation_payload(trades: dict[str, Any]) -> dict[str, Any]:
    rows = [
        row
        for row in trades.get("rows") or []
        if str(row.get("type") or "").lower() in {"liquidation", "deleverage"}
    ]
    total = sum(row.get("usd_amount") or 0.0 for row in rows)
    long_liq = sum(row.get("usd_amount") or 0.0 for row in rows if row.get("side") == "sell")
    short_liq = sum(row.get("usd_amount") or 0.0 for row in rows if row.get("side") == "buy")
    clusters: dict[float, dict[str, Any]] = {}
    prices = [row.get("price") for row in rows if row.get("price") is not None]
    price_step = max((max(prices) - min(prices)) / 12, 1e-9) if len(prices) >= 2 else 1.0
    for row in rows:
        price = row.get("price")
        if price is None:
            continue
        bucket = round(round(price / price_step) * price_step, 8)
        slot = clusters.setdefault(
            bucket,
            {"price": bucket, "count": 0, "notional_usd": 0.0, "long_liq_usd": 0.0, "short_liq_usd": 0.0},
        )
        usd = row.get("usd_amount") or 0.0
        slot["count"] += 1
        slot["notional_usd"] += usd
        if row.get("side") == "sell":
            slot["long_liq_usd"] += usd
        elif row.get("side") == "buy":
            slot["short_liq_usd"] += usd
    cluster_rows = sorted(clusters.values(), key=lambda row: row["notional_usd"], reverse=True)
    for row in cluster_rows:
        row["notional_usd"] = _round(row["notional_usd"], 2)
        row["long_liq_usd"] = _round(row["long_liq_usd"], 2)
        row["short_liq_usd"] = _round(row["short_liq_usd"], 2)
    bias = "none"
    if total:
        if long_liq / total >= 0.6:
            bias = "longs forced out"
        elif short_liq / total >= 0.6:
            bias = "shorts forced out"
        else:
            bias = "mixed"
    return {
        "source": "public recentTrades rows where type is liquidation or deleverage",
        "count": len(rows),
        "notional_usd": _round(total, 2),
        "long_liq_usd": _round(long_liq, 2),
        "short_liq_usd": _round(short_liq, 2),
        "bias": bias,
        "clusters": cluster_rows[:8],
        "rows": rows[:50],
    }


def _funding_history_for(market: dict[str, Any], resolution: str) -> dict[str, Any]:
    if market.get("market_type") != "perp":
        return {"resolution": resolution, "rows": [], "summary": {"bias": "spot market"}}
    market_id = int(market["market_id"])
    count_back = 72 if resolution == "1h" else 60
    raw = _cached(
        f"fundings:{market_id}:{resolution}",
        FUNDING_HISTORY_TTL_S,
        lambda: _client.fundings(market_id, resolution=resolution, count_back=count_back),
    )
    rows = []
    for item in raw.get("fundings") or []:
        rate = _float(item.get("rate"))
        value = _float(item.get("value"))
        rows.append(
            {
                "timestamp": _int(item.get("timestamp")),
                "time_utc": _iso_ms(_int(item.get("timestamp"))),
                "rate": rate,
                "value": value,
                "direction": str(item.get("direction") or ""),
            }
        )
    rows.sort(key=lambda row: row.get("timestamp") or 0)
    rates = [row["rate"] for row in rows if row.get("rate") is not None]
    values = [row["value"] for row in rows if row.get("value") is not None]
    avg_rate = sum(rates) / len(rates) if rates else None
    latest = rows[-1] if rows else None
    positive = sum(1 for rate in rates if rate and rate > 0)
    negative = sum(1 for rate in rates if rate and rate < 0)
    if avg_rate is None:
        bias = "unavailable"
    elif avg_rate > 0:
        bias = "longs paying shorts"
    elif avg_rate < 0:
        bias = "shorts paying longs"
    else:
        bias = "flat"
    return {
        "resolution": raw.get("resolution") or resolution,
        "rows": rows,
        "summary": {
            "count": len(rows),
            "latest_rate": latest.get("rate") if latest else None,
            "latest_direction": latest.get("direction") if latest else None,
            "avg_rate": _round(avg_rate, 8),
            "min_rate": _round(min(rates), 8) if rates else None,
            "max_rate": _round(max(rates), 8) if rates else None,
            "positive_count": positive,
            "negative_count": negative,
            "total_value": _round(sum(values), 8) if values else None,
            "bias": bias,
        },
    }


def _public_pools_payload() -> dict[str, Any]:
    raw = _cached(
        "public-pools:all",
        PUBLIC_POOLS_TTL_S,
        lambda: _client.public_pools_metadata(filter_="all", index=PUBLIC_POOL_CURSOR, limit=25),
    )
    rows = []
    for item in raw.get("public_pools") or []:
        assets = item.get("assets") if isinstance(item.get("assets"), list) else []
        rows.append(
            {
                "account_index": _int(item.get("account_index")),
                "name": str(item.get("name") or ""),
                "account_type": _int(item.get("account_type")),
                "status": _int(item.get("status")),
                "annual_percentage_yield": _float(item.get("annual_percentage_yield")),
                "sharpe_ratio": _float(item.get("sharpe_ratio")),
                "operator_fee": _float(item.get("operator_fee")),
                "total_asset_value": _float(item.get("total_asset_value")),
                "total_spot_value": _float(item.get("total_spot_value")),
                "total_perps_value": _float(item.get("total_perps_value")),
                "asset_symbols": [str(asset.get("symbol") or "") for asset in assets if isinstance(asset, dict)],
            }
        )
    rows.sort(key=lambda row: row.get("total_asset_value") or 0.0, reverse=True)
    total_value = sum(row.get("total_asset_value") or 0.0 for row in rows)
    weighted_apy = None
    if total_value:
        weighted_apy = sum((row.get("annual_percentage_yield") or 0.0) * (row.get("total_asset_value") or 0.0) for row in rows) / total_value
    return {
        "count": len(rows),
        "total_asset_value": _round(total_value, 2),
        "weighted_apy": _round(weighted_apy, 4),
        "top_pool": rows[0] if rows else None,
        "rows": rows[:25],
    }


def _rwa_info_for(market: dict[str, Any]) -> dict[str, Any] | None:
    symbol = str(market.get("symbol") or "").upper().replace("/", "")
    if symbol not in RWA_SYMBOL_HINTS:
        return None
    raw = _cached(
        f"synthetic-spot-info:{symbol}",
        RWA_INFO_TTL_S,
        lambda: _client.synthetic_spot_info(symbol),
    )
    return {
        "symbol": raw.get("symbol") or symbol,
        "source": raw.get("source"),
        "bps_per_day": _float(raw.get("bps_per_day")),
        "expiry_time_ms": _int(raw.get("expiry_time_ms")),
        "expiry_utc": _iso_ms(_int(raw.get("expiry_time_ms"))),
        "spot_close_ms": _int(raw.get("spot_close_ms")),
        "spot_close_utc": _iso_ms(_int(raw.get("spot_close_ms"))),
    }


def _account_position_payload(
    account_index: int,
    market_id: int,
    mark_price: float | None,
) -> tuple[dict[str, Any] | None, str | None]:
    raw, stale_error = _cached_or_stale(
        f"explorer-account-positions:{account_index}",
        EXPLORER_POSITIONS_TTL_S,
        EXPLORER_POSITIONS_STALE_TTL_S,
        lambda: _client.account_positions(account_index),
    )
    positions = raw.get("positions") if isinstance(raw, dict) else {}
    if not isinstance(positions, dict):
        return None, stale_error
    raw_position = positions.get(str(market_id))
    if not isinstance(raw_position, dict):
        raw_position = next(
            (
                item
                for item in positions.values()
                if isinstance(item, dict)
                and _int(item.get("market_index") or item.get("market_id")) == market_id
            ),
            None,
        )
    if not isinstance(raw_position, dict):
        return None, stale_error

    size = _float(raw_position.get("size") or raw_position.get("position"))
    entry = _float(raw_position.get("entry_price") or raw_position.get("avg_entry_price"))
    pnl = _float(raw_position.get("pnl") or raw_position.get("unrealized_pnl"))
    side = str(raw_position.get("side") or "").lower()
    if not side and size is not None:
        side = "long" if size > 0 else "short" if size < 0 else "flat"
    ref_price = mark_price or entry
    position_value = abs(size) * ref_price if size is not None and ref_price is not None else None
    return (
        {
            "side": side or None,
            "size": size,
            "entry_price": entry,
            "pnl_usd": _round(pnl, 2),
            "position_value_usd": _round(position_value, 2),
        },
        stale_error,
    )


def _account_slot(accounts: dict[int, dict[str, Any]], account_index: int) -> dict[str, Any]:
    return accounts.setdefault(
        account_index,
        {
            "account": account_index,
            "roles": set(),
            "trade_count": 0,
            "trade_notional_usd": 0.0,
            "taker_notional_usd": 0.0,
            "maker_notional_usd": 0.0,
            "buy_usd": 0.0,
            "sell_usd": 0.0,
            "book_bid_usd": 0.0,
            "book_ask_usd": 0.0,
            "book_order_count": 0,
            "position": None,
            "source_error": None,
        },
    )


def _traders_payload(symbol: str | None, market_id: int | None) -> dict[str, Any]:
    market = _resolve_market(symbol, market_id)
    resolved_id = int(market["market_id"])
    errors: list[str] = []

    raw_trades, stale_error = _cached_or_stale(
        f"recent-trades:{resolved_id}",
        SNAPSHOT_TTL_S,
        SNAPSHOT_STALE_TTL_S,
        lambda: _client.recent_trades(resolved_id, limit=DEFAULT_TRADE_LIMIT),
    )
    if stale_error:
        errors.append(f"using cached trades: {stale_error}")
    trades = _trade_payload(raw_trades)

    raw_book, stale_error = _cached_or_stale(
        f"order-book-orders:{resolved_id}",
        SNAPSHOT_TTL_S,
        SNAPSHOT_STALE_TTL_S,
        lambda: _client.order_book_orders(resolved_id, limit=DEFAULT_ORDERBOOK_LIMIT),
    )
    if stale_error:
        errors.append(f"using cached order book: {stale_error}")
    book = _book_payload(raw_book, market)
    mark_price = book.get("mid") or market.get("last_trade_price")
    insurance_account = _int(market.get("insurance_fund_account_index"))

    accounts: dict[int, dict[str, Any]] = {}
    for row in trades.get("rows") or []:
        usd = row.get("usd_amount") or 0.0
        side = row.get("side")
        taker_account = _int(row.get("taker_account"))
        maker_account = _int(row.get("maker_account"))
        if taker_account is not None and taker_account != insurance_account:
            slot = _account_slot(accounts, taker_account)
            slot["roles"].add("taker")
            slot["trade_count"] += 1
            slot["trade_notional_usd"] += usd
            slot["taker_notional_usd"] += usd
            slot["buy_usd" if side == "buy" else "sell_usd"] += usd
        if maker_account is not None and maker_account != insurance_account:
            slot = _account_slot(accounts, maker_account)
            slot["roles"].add("maker")
            slot["trade_count"] += 1
            slot["trade_notional_usd"] += usd
            slot["maker_notional_usd"] += usd
            slot["sell_usd" if side == "buy" else "buy_usd"] += usd

    for row in _level_rows(raw_book.get("bids") or [], "bid") + _level_rows(raw_book.get("asks") or [], "ask"):
        owner = _int(row.get("owner_account_index"))
        if owner is None:
            continue
        if owner == insurance_account:
            continue
        slot = _account_slot(accounts, owner)
        slot["roles"].add("book")
        slot["book_order_count"] += 1
        if row["side"] == "bid":
            slot["book_bid_usd"] += row.get("notional_usd") or 0.0
        else:
            slot["book_ask_usd"] += row.get("notional_usd") or 0.0

    ranked_accounts = sorted(
        accounts.values(),
        key=lambda row: max(
            row["trade_notional_usd"],
            row["book_bid_usd"] + row["book_ask_usd"],
        ),
        reverse=True,
    )[:MAX_TRADER_ACCOUNTS]

    for slot in ranked_accounts:
        try:
            position, stale_error = _account_position_payload(int(slot["account"]), resolved_id, mark_price)
            slot["position"] = position
            if stale_error:
                slot["source_error"] = f"using cached explorer positions: {stale_error}"
        except Exception as exc:  # noqa: BLE001
            slot["source_error"] = str(exc)

    rows = []
    for slot in ranked_accounts:
        position = slot.get("position") or {}
        position_value = position.get("position_value_usd") if isinstance(position, dict) else None
        book_notional = slot["book_bid_usd"] + slot["book_ask_usd"]
        net_flow = slot["buy_usd"] - slot["sell_usd"]
        roles = sorted(slot["roles"])
        rows.append(
            {
                "account": slot["account"],
                "roles": roles,
                "role_label": "/".join(roles),
                "trade_count": slot["trade_count"],
                "trade_notional_usd": _round(slot["trade_notional_usd"], 2),
                "taker_notional_usd": _round(slot["taker_notional_usd"], 2),
                "maker_notional_usd": _round(slot["maker_notional_usd"], 2),
                "net_flow_usd": _round(net_flow, 2),
                "buy_usd": _round(slot["buy_usd"], 2),
                "sell_usd": _round(slot["sell_usd"], 2),
                "book_bid_usd": _round(slot["book_bid_usd"], 2),
                "book_ask_usd": _round(slot["book_ask_usd"], 2),
                "book_notional_usd": _round(book_notional, 2),
                "book_order_count": slot["book_order_count"],
                "position": position,
                "source_error": slot.get("source_error"),
                "rank_value_usd": _round(max(position_value or 0.0, slot["trade_notional_usd"], book_notional), 2),
            }
        )
    rows.sort(key=lambda row: row["rank_value_usd"] or 0.0, reverse=True)

    return {
        "as_of_ms": int(time.time() * 1000),
        "as_of_utc": _iso_ms(int(time.time() * 1000)),
        "market": market,
        "source": "recentTrades + orderBookOrders + explorer account positions for non-LLP accounts seen in this market",
        "coverage": {
            "trade_window_start_utc": trades.get("window_start_utc"),
            "trade_window_end_utc": trades.get("window_end_utc"),
            "recent_trade_count": trades.get("count"),
            "accounts_returned": len(rows),
            "max_accounts": MAX_TRADER_ACCOUNTS,
            "excluded_insurance_account": insurance_account,
        },
        "rows": rows,
        "errors": errors,
    }


def _funding_for(market: dict[str, Any]) -> dict[str, Any] | None:
    if market.get("market_type") != "perp":
        return None
    rates = _cached("funding-rates", FUNDING_TTL_S, lambda: _client.funding_rates())
    for item in rates.get("funding_rates") or []:
        if item.get("market_id") == market["market_id"] or str(item.get("symbol") or "").upper() == market["symbol"]:
            return {
                "symbol": item.get("symbol"),
                "market_id": item.get("market_id"),
                "exchange": item.get("exchange"),
                "rate": _float(item.get("rate")),
            }
    return None


def _candles_for(market_id: int, resolution: str) -> dict[str, Any]:
    raw = _cached(
        f"candles:{market_id}:{resolution}",
        CANDLES_TTL_S,
        lambda: _client.candles(market_id, resolution=resolution),
    )
    rows = [
        {
            "t": _int(row.get("t")),
            "time_utc": _iso_ms(_int(row.get("t"))),
            "o": _float(row.get("o")),
            "h": _float(row.get("h")),
            "l": _float(row.get("l")),
            "c": _float(row.get("c")),
            "v": _float(row.get("v")),
            "V": _float(row.get("V")),
        }
        for row in raw.get("c") or []
    ]
    return {"resolution": raw.get("r") or resolution, "rows": rows}


def _positioning(market: dict[str, Any], book: dict[str, Any], trades: dict[str, Any], funding: dict[str, Any] | None) -> dict[str, Any]:
    score = 0.0
    notes: list[str] = []

    buy_share = trades.get("taker_buy_share")
    net_buy = trades.get("net_taker_buy_usd") or 0.0
    total_flow = trades.get("notional_usd") or 0.0
    if buy_share is not None and total_flow > 0:
        flow_score = (buy_share - 0.5) * 120
        score += flow_score
        if buy_share >= 0.58:
            notes.append(f"Aggressive flow leans buy: {buy_share * 100:.1f}% taker-buy notional.")
        elif buy_share <= 0.42:
            notes.append(f"Aggressive flow leans sell: {buy_share * 100:.1f}% taker-buy notional.")
        else:
            notes.append("Recent taker flow is balanced.")
        if abs(net_buy) >= 10_000:
            side = "buy" if net_buy > 0 else "sell"
            notes.append(f"Net taker {side} flow is about ${abs(net_buy):,.0f}.")

    band = next((item for item in book.get("depth_bands") or [] if item.get("bps") == 25), None)
    imbalance = band.get("imbalance") if band else None
    if imbalance is not None:
        score += imbalance * 30
        if imbalance >= 0.2:
            notes.append("Displayed depth is bid-heavy inside 25 bps.")
        elif imbalance <= -0.2:
            notes.append("Displayed depth is ask-heavy inside 25 bps.")
        else:
            notes.append("Displayed depth is balanced inside 25 bps.")

    funding_rate = funding.get("rate") if funding else None
    if funding_rate is not None:
        score += max(-12.0, min(12.0, funding_rate * 200_000))
        if funding_rate > 0:
            notes.append("Funding is positive, so longs are paying shorts.")
        elif funding_rate < 0:
            notes.append("Funding is negative, so shorts are paying longs.")
        else:
            notes.append("Funding is flat.")

    oi_usd = market.get("open_interest_usd")
    daily_volume = market.get("daily_quote_volume")
    if oi_usd is not None and daily_volume:
        ratio = oi_usd / daily_volume if daily_volume else None
        if ratio is not None and ratio < 0.15:
            notes.append("Open interest is small versus 24h volume, so positioning conviction is weak.")
        elif ratio is not None and ratio > 1.5:
            notes.append("Open interest is large versus 24h volume, so positioning is stickier.")

    owner = book.get("insurance_owner_share") or {}
    bid_owner = (owner.get("bid") or {}).get("share")
    ask_owner = (owner.get("ask") or {}).get("share")
    if (bid_owner or 0) > 0.5 and (ask_owner or 0) > 0.5:
        notes.append("Book depth is mostly official/insurance-fund LP liquidity, so depth is not pure crowd sentiment.")

    if not notes:
        notes.append("Insufficient public flow to call positioning.")

    bounded = max(-100.0, min(100.0, score))
    if bounded >= 25:
        label = "bullish flow"
    elif bounded <= -25:
        label = "bearish flow"
    else:
        label = "mixed"
    return {
        "score": _round(bounded, 1),
        "label": label,
        "notes": notes[:5],
    }


def _snapshot_payload(symbol: str | None, market_id: int | None, resolution: str) -> dict[str, Any]:
    market = _resolve_market(symbol, market_id)
    resolved_id = int(market["market_id"])
    errors: list[str] = []

    try:
        detail_payload, stale_error = _cached_or_stale(
            f"order-book-details:{resolved_id}",
            SNAPSHOT_TTL_S,
            SNAPSHOT_STALE_TTL_S,
            lambda: _client.order_book_details(market_id=resolved_id, filter_="all"),
        )
        if stale_error:
            errors.append(f"using cached market details: {stale_error}")
        detail_rows = _market_rows(detail_payload)
        if detail_rows:
            market = {**market, **detail_rows[0]}
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))

    book: dict[str, Any] = {"bids": [], "asks": [], "depth_bands": [], "error": None}
    try:
        raw_book, stale_error = _cached_or_stale(
            f"order-book-orders:{resolved_id}",
            SNAPSHOT_TTL_S,
            SNAPSHOT_STALE_TTL_S,
            lambda: _client.order_book_orders(resolved_id, limit=DEFAULT_ORDERBOOK_LIMIT),
        )
        if stale_error:
            errors.append(f"using cached order book: {stale_error}")
        book = _book_payload(raw_book, market)
    except Exception as exc:  # noqa: BLE001
        book["error"] = str(exc)
        errors.append(str(exc))

    trades: dict[str, Any] = {"rows": [], "largest": [], "count": 0, "error": None}
    try:
        raw_trades, stale_error = _cached_or_stale(
            f"recent-trades:{resolved_id}",
            SNAPSHOT_TTL_S,
            SNAPSHOT_STALE_TTL_S,
            lambda: _client.recent_trades(resolved_id, limit=DEFAULT_TRADE_LIMIT),
        )
        if stale_error:
            errors.append(f"using cached trades: {stale_error}")
        trades = _trade_payload(raw_trades)
    except Exception as exc:  # noqa: BLE001
        trades["error"] = str(exc)
        errors.append(str(exc))

    funding = None
    try:
        funding = _funding_for(market)
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))

    candles = {"resolution": resolution, "rows": [], "error": None}
    try:
        candles = _candles_for(resolved_id, resolution)
    except Exception as exc:  # noqa: BLE001
        candles["error"] = str(exc)
        errors.append(str(exc))

    advanced: dict[str, Any] = {
        "liquidations": _liquidation_payload(trades),
        "funding_history": {"resolution": resolution, "rows": [], "summary": {"bias": "unavailable"}},
        "public_pools": {"count": 0, "rows": []},
        "rwa": None,
    }
    try:
        advanced["funding_history"] = _funding_history_for(market, resolution)
    except Exception as exc:  # noqa: BLE001
        advanced["funding_history"]["error"] = str(exc)
    try:
        advanced["public_pools"] = _public_pools_payload()
    except Exception as exc:  # noqa: BLE001
        advanced["public_pools"] = {"count": 0, "rows": [], "error": str(exc)}
    try:
        advanced["rwa"] = _rwa_info_for(market)
    except Exception as exc:  # noqa: BLE001
        advanced["rwa"] = {"error": str(exc)}

    return {
        "as_of_ms": int(time.time() * 1000),
        "as_of_utc": _iso_ms(int(time.time() * 1000)),
        "market": market,
        "book": book,
        "trades": trades,
        "funding": funding,
        "candles": candles,
        "positioning": _positioning(market, book, trades, funding),
        "advanced": advanced,
        "errors": errors,
    }


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return HTML


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/lighter/markets")
def api_markets() -> JSONResponse:
    try:
        return JSONResponse(_markets_payload())
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/lighter/snapshot")
def api_snapshot(
    symbol: str | None = Query(default=None),
    market_id: int | None = Query(default=None),
    resolution: str = Query(default="1h", pattern="^(1h|1d)$"),
) -> JSONResponse:
    try:
        payload = _cached(
            f"snapshot:{symbol}:{market_id}:{resolution}",
            SNAPSHOT_TTL_S,
            lambda: _snapshot_payload(symbol, market_id, resolution),
        )
        return JSONResponse(payload)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/lighter/traders")
def api_traders(
    symbol: str | None = Query(default=None),
    market_id: int | None = Query(default=None),
) -> JSONResponse:
    try:
        payload = _cached(
            f"traders:{symbol}:{market_id}",
            TRADERS_TTL_S,
            lambda: _traders_payload(symbol, market_id),
        )
        return JSONResponse(payload)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=502)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the read-only Lighter positioning terminal.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8061)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Lighter Positioning Terminal</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #050505;
      --panel: #090909;
      --panel2: #101010;
      --line: #242424;
      --line2: #393939;
      --text: #f4f4f2;
      --muted: #7b7b7b;
      --green: #39d98a;
      --red: #ff3b1f;
      --yellow: #f7c948;
      --blue: #bfc7d5;
      --cyan: #50e3c2;
      --chip: #111111;
      --mono: "SFMono-Regular", "Cascadia Mono", "Roboto Mono", Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.018) 1px, transparent 1px),
        var(--bg);
      background-size: 48px 48px, 48px 48px, auto;
      color: var(--text);
      font: 13px/1.38 var(--mono);
      letter-spacing: 0;
    }
    button, input, select {
      font: inherit;
      color: inherit;
    }
    .shell {
      height: 100vh;
      overflow: hidden;
      display: grid;
      grid-template-columns: clamp(280px, 18vw, 330px) minmax(0, 1fr);
    }
    aside {
      border-right: 1px solid var(--line);
      background: rgba(5,5,5,.96);
      height: 100vh;
      min-height: 0;
      display: flex;
      flex-direction: column;
    }
    .brand {
      height: 64px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      border-bottom: 1px solid var(--line);
    }
    .brand strong { font-size: 15px; letter-spacing: .08em; }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--yellow);
      display: inline-block;
      margin-right: 7px;
    }
    .status-dot.live { background: var(--green); }
    .controls {
      padding: 14px;
      display: grid;
      gap: 10px;
      border-bottom: 1px solid var(--line);
    }
    .search {
      width: 100%;
      height: 42px;
      border: 1px solid var(--line2);
      border-radius: 0;
      background: #050505;
      padding: 0 12px;
      outline: none;
    }
    .filters {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    select {
      height: 40px;
      border: 1px solid var(--line2);
      border-radius: 0;
      background: #050505;
      padding: 0 10px;
    }
    .market-counts {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
    }
    .pill {
      background: var(--chip);
      border: 1px solid var(--line);
      border-radius: 0;
      padding: 3px 8px;
      white-space: nowrap;
    }
    .markets {
      overflow: auto;
      padding: 10px;
      display: grid;
      gap: 6px;
      align-content: start;
      flex: 1;
      min-height: 0;
    }
    .market-row {
      border: 1px solid transparent;
      border-radius: 0;
      background: transparent;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      padding: 10px;
      cursor: pointer;
      text-align: left;
      min-height: 64px;
    }
    .market-row:hover { border-color: var(--line2); background: #0d0d0d; }
    .market-row.active { border-color: var(--red); background: #15100f; }
    .sym { font-weight: 800; font-size: 14px; }
    .sub { color: var(--muted); font-size: 12px; margin-top: 3px; }
    .row-price { text-align: right; }
    .up { color: var(--green); }
    .down { color: var(--red); }
    main { min-width: 0; height: 100vh; overflow: hidden; display: flex; flex-direction: column; }
    header {
      min-height: 74px;
      border-bottom: 1px solid var(--line);
      background: rgba(7,7,7,.98);
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
      gap: 14px;
      padding: 10px 16px;
    }
    .headline {
      display: flex;
      align-items: baseline;
      gap: 10px;
      min-width: 0;
    }
    .headline h1 {
      margin: 0;
      font-size: 32px;
      line-height: 1;
      letter-spacing: .02em;
    }
    .headline .meta { color: var(--muted); font-size: 13px; }
    .top-actions { display: flex; align-items: center; gap: 8px; }
    .icon-btn {
      width: 34px;
      height: 34px;
      border: 1px solid var(--line2);
      border-radius: 0;
      background: var(--panel2);
      cursor: pointer;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(660px, 1fr) clamp(360px, 25vw, 430px);
      gap: 12px;
      padding: 12px;
      min-height: 0;
      align-items: stretch;
      flex: 1 1 auto;
      overflow: hidden;
    }
    .left-stack, .right-stack {
      display: grid;
      gap: 14px;
      align-content: start;
      min-width: 0;
      min-height: 0;
      overflow: auto;
    }
    .right-stack { min-height: 0; }
    .cards {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 10px;
    }
    .card, .panel {
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 0;
    }
    .card {
      min-height: 90px;
      padding: 14px;
    }
    .label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
    }
    .value {
      margin-top: 6px;
      font-size: clamp(18px, 1.1vw, 23px);
      font-weight: 800;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .panel-title {
      min-height: 42px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 14px;
      border-bottom: 1px solid var(--line);
      color: #cfd8e5;
      font-weight: 800;
    }
    .panel-title span:last-child {
      color: var(--muted);
      font-weight: 500;
      font-size: 11px;
    }
    .chart-wrap { height: clamp(300px, 34vh, 430px); padding: 14px; position: relative; }
    canvas { width: 100%; height: 100%; display: block; }
    .split {
      display: none;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid #121b27;
      text-align: right;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    th:first-child, td:first-child { text-align: left; }
    th {
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
    }
    .table-wrap { max-height: 330px; overflow: auto; }
    .right-stack .table-wrap { max-height: clamp(150px, 20vh, 245px); }
    .ticker-tape {
      flex: 0 0 58px;
      min-height: 58px;
      display: grid;
      grid-auto-flow: column;
      grid-auto-columns: minmax(170px, 220px);
      gap: 1px;
      overflow: auto;
      border-bottom: 1px solid var(--line);
      background: var(--line);
    }
    .ticker-chip {
      min-height: 58px;
      padding: 10px 12px;
      background: #070707;
      cursor: pointer;
      border: 0;
      text-align: left;
    }
    .ticker-chip strong { display: block; font-size: 13px; }
    .ticker-chip span { display: flex; justify-content: space-between; gap: 10px; margin-top: 4px; color: var(--muted); }
    .ticker-chip.active { background: #170b08; outline: 1px solid var(--red); outline-offset: -1px; }
    .market-matrix {
      min-height: 260px;
    }
    .matrix-wrap { max-height: 300px; overflow: auto; }
    .matrix-row { cursor: pointer; }
    .matrix-row:hover td { background: #101010; }
    .matrix-row.active td { background: #170b08; color: var(--text); }
    .book-row td { position: relative; }
    .heat {
      position: absolute;
      top: 1px;
      bottom: 1px;
      right: 0;
      z-index: 0;
      opacity: .23;
    }
    .heat.ask { background: var(--red); }
    .heat.bid { background: var(--green); }
    .book-row span { position: relative; z-index: 1; }
    .stat-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 1px;
      background: var(--line);
      border-top: 1px solid var(--line);
    }
    .stat-strip > div {
      background: #070707;
      padding: 14px;
      min-width: 0;
    }
    .mini-label { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    .mini-value { margin-top: 6px; font-size: 17px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .summary {
      padding: 14px;
      display: grid;
      gap: 12px;
    }
    .score-line {
      display: grid;
      grid-template-columns: 72px 1fr;
      align-items: center;
      gap: 10px;
    }
    .score {
      font-size: 22px;
      font-weight: 900;
    }
    .bar {
      height: 10px;
      border-radius: 0;
      background: #172231;
      overflow: hidden;
    }
    .bar > div {
      height: 100%;
      width: 50%;
      background: var(--yellow);
    }
    .notes {
      margin: 0;
      padding-left: 18px;
      color: #cbd5e1;
    }
    .notes li { margin: 4px 0; }
    .depth-grid {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 8px;
      padding: 14px;
    }
    .depth-cell {
      border: 1px solid var(--line);
      background: #090f17;
      border-radius: 0;
      padding: 10px;
      min-width: 0;
    }
    .depth-cell strong { display: block; font-size: 13px; margin-bottom: 3px; }
    .bottom-panel {
      margin: 0 12px 12px;
      min-height: 0;
      overflow: hidden;
      flex: 0 0 clamp(300px, 32vh, 370px);
      display: flex;
      flex-direction: column;
    }
    .bottom-tabs {
      min-height: 48px;
      display: flex;
      align-items: stretch;
      gap: 2px;
      padding: 0 10px;
      border-bottom: 1px solid var(--line);
      overflow-x: auto;
      overflow-y: hidden;
      flex: 0 0 auto;
    }
    .tab-btn {
      height: 48px;
      border: 0;
      border-bottom: 2px solid transparent;
      background: transparent;
      color: var(--muted);
      cursor: pointer;
      font-weight: 800;
      text-transform: uppercase;
      white-space: nowrap;
      display: flex;
      align-items: center;
      gap: 7px;
      padding: 0 10px;
    }
    .tab-btn.active {
      border-bottom-color: var(--red);
      color: var(--text);
      background: #0d0d0d;
    }
    .tab-count {
      min-width: 22px;
      height: 18px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1px solid var(--line2);
      color: var(--muted);
      background: #060606;
      font-size: 10px;
      padding: 0 5px;
    }
    .tab-count.hot { color: var(--red); border-color: rgba(255,59,31,.55); background: rgba(255,59,31,.09); }
    .tab-count.good { color: var(--green); border-color: rgba(57,217,138,.55); background: rgba(57,217,138,.08); }
    .tab-panel { display: none; }
    .tab-panel.active {
      display: flex;
      flex-direction: column;
      min-height: 0;
      flex: 1 1 auto;
    }
    .tab-meta {
      min-height: 34px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 20px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
    }
    .wide-table { max-height: 320px; overflow: auto; flex: 1 1 auto; min-height: 0; }
    .wide-table table { min-width: 980px; }
    .wide-table th, .wide-table td { padding: 8px 10px; }
    .side-chip {
      display: inline-block;
      min-width: 52px;
      padding: 2px 7px;
      border: 1px solid var(--line2);
      text-align: center;
      text-transform: uppercase;
      font-size: 11px;
    }
    .side-chip.long { color: var(--green); border-color: rgba(57,217,138,.45); background: rgba(57,217,138,.08); }
    .side-chip.short { color: var(--red); border-color: rgba(255,59,31,.45); background: rgba(255,59,31,.08); }
    .side-chip.flat { color: var(--muted); }
    .info-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(150px, 1fr));
      gap: 1px;
      background: var(--line);
    }
    .info-cell {
      background: #070707;
      padding: 14px;
      min-height: 78px;
    }
    .info-cell strong { display: block; margin-top: 6px; font-size: 18px; }
    .empty-state {
      margin: 12px;
      padding: 14px;
      border: 1px solid var(--line);
      background: #07101a;
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 12px;
      align-items: center;
    }
    .empty-state strong { display: block; font-size: 15px; margin-bottom: 4px; }
    .empty-state .pill { color: var(--yellow); }
    .api-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(240px, 1fr));
      gap: 1px;
      background: var(--line);
    }
    .api-list > div {
      background: #070707;
      padding: 14px;
      min-height: 92px;
    }
    .terminal-mark {
      color: var(--red);
      font-weight: 900;
      margin-left: 6px;
    }
    .muted { color: var(--muted); }
    .err {
      color: var(--yellow);
      padding: 10px;
      border-top: 1px solid var(--line);
      display: none;
    }
    .err.show { display: block; }
    @media (max-width: 1380px) {
      .grid { grid-template-columns: minmax(0, 1fr) minmax(330px, 380px); }
      .cards { grid-template-columns: repeat(3, 1fr); }
    }
    @media (max-width: 1180px) {
      .shell { grid-template-columns: 270px minmax(0, 1fr); }
      .grid { grid-template-columns: 1fr; }
      .right-stack { grid-template-columns: 1fr; }
      .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .info-grid, .api-list { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 980px) {
      .shell { grid-template-columns: 1fr; }
      aside { height: auto; min-height: auto; max-height: 34vh; }
      .brand { height: 52px; }
      .controls { padding: 10px 12px; }
      main { height: auto; min-height: 66vh; overflow: visible; }
      .grid { overflow: visible; flex: 0 0 auto; }
      .left-stack, .right-stack { overflow: visible; }
      .bottom-panel { flex-basis: auto; min-height: 360px; }
      header { grid-template-columns: 1fr; }
      .right-stack, .split { grid-template-columns: 1fr; }
      .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .info-grid, .api-list { grid-template-columns: 1fr; }
      .chart-wrap { height: 330px; }
      .headline { align-items: flex-start; flex-direction: column; gap: 6px; }
      .empty-state { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside>
      <div class="brand">
        <strong>LIGHTERDASH<span class="terminal-mark">■</span></strong>
        <span class="muted"><span id="ws-dot" class="status-dot"></span><span id="ws-label">REST</span></span>
      </div>
      <div class="controls">
        <input id="search" class="search" autocomplete="off" placeholder="Search all tickers">
        <div class="filters">
          <select id="type-filter">
            <option value="all">All types</option>
            <option value="perp">Perps</option>
            <option value="spot">Spot</option>
          </select>
          <select id="status-filter">
            <option value="all">All status</option>
            <option value="active">Active</option>
            <option value="inactive">Inactive</option>
          </select>
        </div>
        <div id="counts" class="market-counts"></div>
      </div>
      <div id="markets" class="markets"></div>
    </aside>
    <main>
      <header>
        <div class="headline">
          <h1 id="title">Loading</h1>
          <div id="subtitle" class="meta"></div>
        </div>
        <div class="top-actions">
          <select id="resolution">
            <option value="1h">1h</option>
            <option value="1d">1d</option>
          </select>
          <button id="refresh" class="icon-btn" title="Refresh">R</button>
        </div>
      </header>
      <section id="tape" class="ticker-tape"></section>
      <section class="grid">
        <div class="left-stack">
          <div class="cards">
            <div class="card"><div class="label">Last</div><div id="last" class="value">--</div></div>
            <div class="card"><div class="label">Mark / Index</div><div id="mark" class="value">--</div></div>
            <div class="card"><div class="label">24h Change</div><div id="change" class="value">--</div></div>
            <div class="card"><div class="label">Open Interest</div><div id="oi" class="value">--</div></div>
            <div class="card"><div class="label">24h Volume</div><div id="volume" class="value">--</div></div>
            <div class="card"><div class="label">Funding</div><div id="funding" class="value">--</div></div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>Price</span><span id="chart-meta">Candles</span></div>
            <div class="chart-wrap"><canvas id="chart"></canvas></div>
            <div class="stat-strip">
              <div><div class="mini-label">Flow CVD</div><div id="mini-flow" class="mini-value">--</div></div>
              <div><div class="mini-label">Buy Share</div><div id="mini-buy-share" class="mini-value">--</div></div>
              <div><div class="mini-label">Book LLP</div><div id="mini-llp" class="mini-value">--</div></div>
              <div><div class="mini-label">Range</div><div id="mini-range" class="mini-value">--</div></div>
            </div>
          </div>
          <div class="split">
            <div class="panel">
              <div class="panel-title"><span>Depth Imbalance</span><span>public book</span></div>
              <div id="depth" class="depth-grid"></div>
            </div>
            <div class="panel">
              <div class="panel-title"><span>Positioning</span><span>public inference</span></div>
              <div class="summary">
                <div class="score-line">
                  <div id="score" class="score">--</div>
                  <div class="bar"><div id="score-bar"></div></div>
                </div>
                <div id="bias" class="muted">Loading</div>
                <ul id="notes" class="notes"></ul>
              </div>
            </div>
          </div>
        </div>
        <div class="right-stack">
          <div class="panel">
            <div class="panel-title"><span>Order Book</span><span id="spread">--</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Ask</th><th>Size</th><th>USD</th></tr></thead>
                <tbody id="asks"></tbody>
              </table>
              <table>
                <thead><tr><th>Bid</th><th>Size</th><th>USD</th></tr></thead>
                <tbody id="bids"></tbody>
              </table>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>Trades</span><span id="flow">--</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Side</th><th>Price</th><th>USD</th></tr></thead>
                <tbody id="trades"></tbody>
              </table>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>Large Prints</span><span>recent 100</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Side</th><th>Price</th><th>USD</th></tr></thead>
                <tbody id="prints"></tbody>
              </table>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>Top Takers</span><span>recent 100</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Acct</th><th>Net</th><th>USD</th></tr></thead>
                <tbody id="takers"></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>
      <section class="bottom-panel panel">
        <nav class="bottom-tabs">
          <button class="tab-btn active" data-tab="top-traders"><span>Top Traders</span><span id="tab-count-top-traders" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="flow"><span>Flow</span><span id="tab-count-flow" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="liquidations"><span>Liquidations</span><span id="tab-count-liquidations" class="tab-count">0</span></button>
          <button class="tab-btn" data-tab="liquidity"><span>Liquidity</span><span id="tab-count-liquidity" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="funding-oi"><span>Funding/OI</span><span id="tab-count-funding-oi" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="pools"><span>Pools</span><span id="tab-count-pools" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="rwa"><span>RWA</span><span id="tab-count-rwa" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="scanner"><span>All Tickers</span><span id="tab-count-scanner" class="tab-count">--</span></button>
          <button class="tab-btn" data-tab="api-notes"><span>API Notes</span></button>
        </nav>
        <div id="top-traders-panel" class="tab-panel active">
          <div class="tab-meta"><span id="trader-meta">Select a ticker</span><span id="trader-source">recent accounts + explorer positions</span></div>
          <div class="wide-table">
            <table>
              <thead><tr><th>Account</th><th>Role</th><th>Side</th><th>Position</th><th>Entry</th><th>PnL</th><th>Net Flow</th><th>Trade Vol</th><th>Resting Liq</th></tr></thead>
              <tbody id="trader-rows"></tbody>
            </table>
          </div>
        </div>
        <div id="flow-panel" class="tab-panel">
          <div class="tab-meta"><span id="flow-meta">recentTrades window</span><span>taker side is inferred from maker ask flag</span></div>
          <div class="wide-table">
            <table>
              <thead><tr><th>Time</th><th>Side</th><th>Price</th><th>Size</th><th>USD</th><th>Taker</th><th>Maker</th></tr></thead>
              <tbody id="flow-rows"></tbody>
            </table>
          </div>
        </div>
        <div id="liquidations-panel" class="tab-panel">
          <div class="tab-meta"><span id="liquidation-meta">public liquidation tape</span><span id="liquidation-bias">recentTrades liquidation rows</span></div>
          <div id="liquidation-empty" class="empty-state" hidden></div>
          <div id="liquidation-grid" class="info-grid"></div>
          <div class="wide-table">
            <table>
              <thead><tr><th>Time</th><th>Side</th><th>Price</th><th>Size</th><th>USD</th><th>Taker</th><th>Maker</th></tr></thead>
              <tbody id="liquidation-rows"></tbody>
            </table>
          </div>
        </div>
        <div id="liquidity-panel" class="tab-panel">
          <div class="tab-meta"><span>Depth bands and LLP concentration</span><span id="liquidity-meta">orderBookOrders</span></div>
          <div id="liquidity-grid" class="info-grid"></div>
        </div>
        <div id="funding-oi-panel" class="tab-panel">
          <div class="tab-meta"><span>Carry, open interest, volume, and range</span><span id="funding-meta">market stats</span></div>
          <div id="funding-grid" class="info-grid"></div>
          <div class="wide-table">
            <table>
              <thead><tr><th>Time</th><th>Rate</th><th>Direction</th><th>Value</th></tr></thead>
              <tbody id="funding-history-rows"></tbody>
            </table>
          </div>
        </div>
        <div id="pools-panel" class="tab-panel">
          <div class="tab-meta"><span id="pools-meta">Public pools</span><span>publicPoolsMetadata</span></div>
          <div id="pools-grid" class="info-grid"></div>
          <div class="wide-table">
            <table>
              <thead><tr><th>Pool</th><th>Account</th><th>APY</th><th>Sharpe</th><th>Total Value</th><th>Perps</th><th>Assets</th></tr></thead>
              <tbody id="pool-rows"></tbody>
            </table>
          </div>
        </div>
        <div id="rwa-panel" class="tab-panel">
          <div class="tab-meta"><span id="rwa-meta">Synthetic/RWA context</span><span>syntheticSpotInfo</span></div>
          <div id="rwa-grid" class="info-grid"></div>
        </div>
        <div id="scanner-panel" class="tab-panel market-matrix">
          <div class="tab-meta"><span>All Lighter Tickers</span><span id="matrix-meta">scanner</span></div>
          <div class="matrix-wrap">
            <table>
              <thead><tr><th>Symbol</th><th>Type</th><th>Status</th><th>Last</th><th>24h</th><th>Funding</th><th>Vol/OI</th><th>Signal</th><th>Volume</th></tr></thead>
              <tbody id="market-matrix"></tbody>
            </table>
          </div>
        </div>
        <div id="api-notes-panel" class="tab-panel">
          <div class="tab-meta"><span>What this dashboard can and cannot read</span><span>public read-only mode</span></div>
          <div class="api-list">
            <div><div class="mini-label">Top Traders</div><strong>Recent trader accounts</strong><p class="muted">Built from recentTrades taker/maker account IDs, orderBookOrders owner IDs, and public explorer positions for those accounts.</p></div>
            <div><div class="mini-label">Not Available Yet</div><strong>Complete whale leaderboard</strong><p class="muted">A Hyperdash-style full open-position ranking needs a global position index or a crawler over account positions.</p></div>
            <div><div class="mini-label">Advanced MVP</div><strong>Funding, pools, RWA, liquidations</strong><p class="muted">Uses fundings, publicPoolsMetadata, syntheticSpotInfo, and public liquidation/deleverage rows from recentTrades where available.</p></div>
            <div><div class="mini-label">Rate Limit</div><strong>recentTrades is expensive</strong><p class="muted">The dashboard caches and backs off so the flow tabs do not blank on 429 responses.</p></div>
            <div><div class="mini-label">Safe Mode</div><strong>No trading keys</strong><p class="muted">This page only reads public market, trade, book, funding, candle, and explorer position data.</p></div>
          </div>
        </div>
      </section>
      <div id="error" class="err"></div>
    </main>
  </div>
<script>
const state = {
  markets: [],
  selected: null,
  snapshot: null,
  traders: null,
  ws: null,
  reconnectTimer: null,
  requestSeq: 0,
  traderSeq: 0,
  activeTab: "top-traders",
};

const $ = (id) => document.getElementById(id);
const fmt = (n, d=2) => n === null || n === undefined || Number.isNaN(Number(n)) ? "--" : Number(n).toLocaleString(undefined, {maximumFractionDigits:d});
const money = (n) => {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "--";
  const abs = Math.abs(Number(n));
  if (abs < 1000) return "$" + Number(n).toLocaleString(undefined, {maximumFractionDigits:0});
  return new Intl.NumberFormat(undefined, {
    style: "currency",
    currency: "USD",
    notation: "compact",
    compactDisplay: "short",
    maximumFractionDigits: abs >= 1_000_000 ? 1 : 0,
  }).format(Number(n));
};
const pct = (n) => n === null || n === undefined ? "--" : `${Number(n).toFixed(2)}%`;
const cls = (n) => Number(n) >= 0 ? "up" : "down";

function setTabCount(tabName, value, tone="") {
  const el = $(`tab-count-${tabName}`);
  if (!el) return;
  el.textContent = String(value);
  el.className = `tab-count ${tone}`.trim();
}

function qs() {
  const p = new URLSearchParams(location.search);
  return {
    symbol: p.get("symbol") || p.get("ticker") || "",
    marketId: p.get("market_id") || "",
  };
}

async function getJSON(url) {
  const res = await fetch(url, {cache: "no-store"});
  if (!res.ok) throw new Error(`${url} ${res.status}`);
  return res.json();
}

async function loadMarkets() {
  const payload = await getJSON("/api/lighter/markets");
  state.markets = payload.markets || [];
  renderCounts(payload.counts || {});
  const wanted = qs();
  let selected = null;
  if (wanted.marketId) selected = state.markets.find(m => String(m.market_id) === wanted.marketId);
  if (!selected && wanted.symbol) selected = state.markets.find(m => m.symbol === wanted.symbol.toUpperCase());
  if (!selected) selected = state.markets.find(m => m.status === "active" && !m.hidden) || state.markets[0];
  renderMarkets();
  if (selected) await selectMarket(selected, false);
}

function renderCounts(counts) {
  $("counts").innerHTML = [
    ["Total", counts.total],
    ["Active", counts.active],
    ["Perp", counts.perp],
    ["Spot", counts.spot],
  ].map(([k,v]) => `<span class="pill">${k} ${v ?? 0}</span>`).join("");
}

function visibleMarkets() {
  const q = $("search").value.trim().toUpperCase();
  const type = $("type-filter").value;
  const status = $("status-filter").value;
  return state.markets.filter(m => {
    if (q && !m.symbol.includes(q)) return false;
    if (type !== "all" && m.market_type !== type) return false;
    if (status === "active" && m.status !== "active") return false;
    if (status === "inactive" && m.status === "active") return false;
    return true;
  });
}

function renderMarkets() {
  const visible = visibleMarkets();
  renderTape();
  renderMatrix(visible);
  const rows = visible.map(m => {
    const ch = m.daily_price_change_pct;
    const active = state.selected && state.selected.market_id === m.market_id ? " active" : "";
    return `<button class="market-row${active}" data-id="${m.market_id}">
      <div><div class="sym">${m.symbol}</div><div class="sub">${m.market_type} · ${m.status} · ${money(m.daily_quote_volume)}</div></div>
      <div class="row-price"><div>${fmt(m.last_trade_price, m.price_decimals ?? 4)}</div><div class="${cls(ch)}">${pct(ch)}</div></div>
    </button>`;
  }).join("");
  $("markets").innerHTML = rows || `<div class="muted" style="padding:12px">No tickers match.</div>`;
  document.querySelectorAll(".market-row").forEach(btn => {
    btn.addEventListener("click", () => {
      const market = state.markets.find(m => String(m.market_id) === btn.dataset.id);
      if (market) selectMarket(market, true);
    });
  });
}

function renderTape() {
  const top = state.markets
    .filter(m => m.status === "active")
    .slice()
    .sort((a, b) => (b.daily_quote_volume || 0) - (a.daily_quote_volume || 0))
    .slice(0, 16);
  $("tape").innerHTML = top.map(m => {
    const active = state.selected && state.selected.market_id === m.market_id ? " active" : "";
    return `<button class="ticker-chip${active}" data-id="${m.market_id}">
      <strong>${escapeHtml(m.symbol)}</strong>
      <span><em class="${cls(m.daily_price_change_pct)}">${pct(m.daily_price_change_pct)}</em><em>${money(m.daily_quote_volume)}</em></span>
    </button>`;
  }).join("");
  document.querySelectorAll(".ticker-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      const market = state.markets.find(m => String(m.market_id) === btn.dataset.id);
      if (market) selectMarket(market, true);
    });
  });
}

function renderMatrix(rows) {
  const selectedId = state.selected?.market_id;
  $("matrix-meta").textContent = `${rows.length} shown`;
  setTabCount("scanner", rows.length);
  $("market-matrix").innerHTML = rows.map(m => {
    const active = selectedId === m.market_id ? " active" : "";
    const funding = m.funding_rate === null || m.funding_rate === undefined ? "--" : `${(Number(m.funding_rate) * 100).toFixed(4)}%`;
    const volOi = m.oi_volume_ratio === null || m.oi_volume_ratio === undefined ? "--" : `${Number(m.oi_volume_ratio).toFixed(2)}x`;
    return `<tr class="matrix-row${active}" data-id="${m.market_id}">
      <td><strong>${escapeHtml(m.symbol)}</strong></td>
      <td>${m.market_type}</td>
      <td>${m.status}</td>
      <td>${fmt(m.last_trade_price, m.price_decimals ?? 4)}</td>
      <td class="${cls(m.daily_price_change_pct)}">${pct(m.daily_price_change_pct)}</td>
      <td class="${cls(m.funding_rate || 0)}">${funding}</td>
      <td>${volOi}</td>
      <td><strong class="${cls(m.scanner_score || 0)}">${escapeHtml(m.scanner_label || "mixed")}</strong></td>
      <td>${money(m.daily_quote_volume)}</td>
    </tr>`;
  }).join("");
  document.querySelectorAll(".matrix-row").forEach(row => {
    row.addEventListener("click", () => {
      const market = state.markets.find(m => String(m.market_id) === row.dataset.id);
      if (market) selectMarket(market, true);
    });
  });
}

async function selectMarket(market, pushUrl) {
  state.selected = market;
  state.traders = null;
  renderMarkets();
  renderTraders(null);
  if (pushUrl) history.replaceState(null, "", `?symbol=${encodeURIComponent(market.symbol)}`);
  $("title").textContent = market.symbol;
  $("subtitle").textContent = `${market.market_type} · market ${market.market_id} · ${market.status}`;
  await loadSnapshot();
  loadTraders().catch(err => renderTraders({error: err.message || String(err), rows: []}));
  connectWS();
}

async function loadSnapshot() {
  if (!state.selected) return;
  const seq = ++state.requestSeq;
  const selectedId = state.selected.market_id;
  const resolution = $("resolution").value;
  const payload = await getJSON(`/api/lighter/snapshot?market_id=${selectedId}&resolution=${resolution}`);
  if (!state.selected || state.selected.market_id !== selectedId || seq !== state.requestSeq) return;
  state.snapshot = payload;
  renderSnapshot(payload);
}

function renderSnapshot(p) {
  const m = p.market || {};
  const b = p.book || {};
  const t = p.trades || {};
  const f = p.funding || {};
  const advanced = p.advanced || {};
  $("last").textContent = fmt(m.last_trade_price, m.price_decimals ?? 4);
  $("mark").textContent = b.mid ? fmt(b.mid, m.price_decimals ?? 4) : "--";
  $("change").textContent = pct(m.daily_price_change_pct);
  $("change").className = "value " + cls(m.daily_price_change_pct);
  $("oi").textContent = m.open_interest_usd ? money(m.open_interest_usd) : fmt(m.open_interest, m.size_decimals ?? 4);
  $("volume").textContent = money(m.daily_quote_volume);
  $("funding").textContent = f && f.rate !== undefined ? `${(Number(f.rate) * 100).toFixed(4)}%` : "--";
  $("funding").className = "value " + cls(f && f.rate ? f.rate : 0);
  $("spread").textContent = b.spread_bps !== null && b.spread_bps !== undefined ? `${fmt(b.spread, m.price_decimals ?? 4)} / ${fmt(b.spread_bps, 2)} bps` : "--";
  $("flow").textContent = `${money(t.net_taker_buy_usd)} net`;
  $("flow").className = cls(t.net_taker_buy_usd);
  $("mini-flow").textContent = money(t.net_taker_buy_usd);
  $("mini-flow").className = "mini-value " + cls(t.net_taker_buy_usd);
  $("mini-buy-share").textContent = t.taker_buy_share === null || t.taker_buy_share === undefined ? "--" : `${(t.taker_buy_share * 100).toFixed(1)}%`;
  const bidLlp = ((b.insurance_owner_share || {}).bid || {}).share;
  const askLlp = ((b.insurance_owner_share || {}).ask || {}).share;
  $("mini-llp").textContent = bidLlp !== undefined && askLlp !== undefined ? `${((bidLlp + askLlp) * 50).toFixed(1)}%` : "--";
  $("mini-range").textContent = m.daily_low !== undefined && m.daily_high !== undefined ? `${fmt(m.daily_low, m.price_decimals ?? 4)} / ${fmt(m.daily_high, m.price_decimals ?? 4)}` : "--";
  renderBook("asks", b.asks || [], "ask");
  renderBook("bids", b.bids || [], "bid");
  renderTrades("trades", t.rows || []);
  renderTrades("prints", t.largest || []);
  renderTakers(t.top_takers || []);
  renderFlowTab(t);
  renderLiquidityTab(b);
  renderFundingTab(m, b, t, f);
  renderLiquidationsTab((advanced.liquidations || {}));
  renderFundingHistory((advanced.funding_history || {}));
  renderPoolsTab((advanced.public_pools || {}));
  renderRwaTab((advanced.rwa || null), m);
  renderDepth(b.depth_bands || []);
  renderPositioning(p.positioning || {});
  renderChart((p.candles || {}).rows || [], (t.rows || []).slice().reverse());
  const errors = p.errors || [];
  const cachedErrors = errors.filter(e => String(e).startsWith("using cached"));
  const hardErrors = errors.filter(e => {
    const msg = String(e);
    return !msg.startsWith("using cached") && !msg.includes("429") && !msg.includes("Too Many Requests");
  });
  const err = hardErrors.length ? hardErrors.join(" | ") : cachedErrors.length ? "Using cached data after Lighter rate-limited one or more endpoints." : "";
  $("error").textContent = err;
  $("error").className = "err" + (err ? " show" : "");
}

async function loadTraders() {
  if (!state.selected) return;
  const seq = ++state.traderSeq;
  const selectedId = state.selected.market_id;
  const payload = await getJSON(`/api/lighter/traders?market_id=${selectedId}`);
  if (!state.selected || state.selected.market_id !== selectedId || seq !== state.traderSeq) return;
  state.traders = payload;
  renderTraders(payload);
}

function accountLabel(account) {
  const raw = String(account ?? "");
  if (raw.length <= 10) return raw || "--";
  return `${raw.slice(0, 6)}...${raw.slice(-4)}`;
}

function roleLabel(row) {
  const role = row.role_label || (row.roles || []).join("/");
  return role || "--";
}

function sideChip(side) {
  const normalized = String(side || "flat").toLowerCase();
  const label = normalized === "long" ? "Long" : normalized === "short" ? "Short" : normalized === "buy" ? "Buy" : normalized === "sell" ? "Sell" : "--";
  const klass = normalized === "long" || normalized === "buy" ? "long" : normalized === "short" || normalized === "sell" ? "short" : "flat";
  return `<span class="side-chip ${klass}">${label}</span>`;
}

function renderTraders(payload) {
  if (!payload) {
    $("trader-meta").textContent = "Loading top traders";
    $("trader-rows").innerHTML = `<tr><td colspan="9" class="muted">Loading trader accounts...</td></tr>`;
    return;
  }
  if (payload.error) {
    $("trader-meta").textContent = "Trader data unavailable";
    $("trader-rows").innerHTML = `<tr><td colspan="9" class="down">${escapeHtml(payload.error)}</td></tr>`;
    return;
  }
  const rows = payload.rows || [];
  const coverage = payload.coverage || {};
  $("trader-meta").textContent = `${rows.length} accounts · ${coverage.recent_trade_count ?? 0} recent trades`;
  $("trader-source").textContent = coverage.trade_window_end_utc || payload.source || "recent accounts";
  setTabCount("top-traders", rows.length, rows.length ? "good" : "");
  $("trader-rows").innerHTML = rows.map(row => {
    const pos = row.position || {};
    const side = pos.side || (row.net_flow_usd >= 0 ? "buy" : "sell");
    const positionValue = pos.position_value_usd ?? row.rank_value_usd;
    return `<tr>
      <td><strong>${accountLabel(row.account)}</strong></td>
      <td>${escapeHtml(roleLabel(row))}</td>
      <td>${sideChip(side)}</td>
      <td>${money(positionValue)}</td>
      <td>${fmt(pos.entry_price, state.selected?.price_decimals ?? 4)}</td>
      <td class="${cls(pos.pnl_usd || 0)}">${pos.pnl_usd === null || pos.pnl_usd === undefined ? "--" : money(pos.pnl_usd)}</td>
      <td class="${cls(row.net_flow_usd)}">${money(row.net_flow_usd)}</td>
      <td>${money(row.trade_notional_usd)}</td>
      <td>${money(row.book_notional_usd)}</td>
    </tr>`;
  }).join("") || `<tr><td colspan="9" class="muted">No recent trader accounts for this ticker.</td></tr>`;
}

function renderFlowTab(t) {
  const rows = t.rows || [];
  $("flow-meta").textContent = `${rows.length} recent trades · net ${money(t.net_taker_buy_usd)}`;
  setTabCount("flow", rows.length, rows.length ? "good" : "");
  $("flow-rows").innerHTML = rows.slice(0, 80).map(r => `<tr>
    <td>${escapeHtml((r.time_utc || "").slice(11, 19))}</td>
    <td>${sideChip(r.side)}</td>
    <td>${fmt(r.price, state.selected?.price_decimals ?? 4)}</td>
    <td>${fmt(r.size, state.selected?.size_decimals ?? 4)}</td>
    <td>${money(r.usd_amount)}</td>
    <td>${accountLabel(r.taker_account)}</td>
    <td>${accountLabel(r.maker_account)}</td>
  </tr>`).join("") || `<tr><td colspan="7" class="muted">No recent trades returned.</td></tr>`;
}

function renderLiquidityTab(b) {
  const owner = b.insurance_owner_share || {};
  const bidOwner = (owner.bid || {}).share;
  const askOwner = (owner.ask || {}).share;
  const bands = b.depth_bands || [];
  setTabCount("liquidity", bands.length);
  const cells = [
    ["Spread", b.spread_bps === null || b.spread_bps === undefined ? "--" : `${fmt(b.spread_bps, 2)} bps`, `${fmt(b.spread, state.selected?.price_decimals ?? 4)} wide`],
    ["Best Bid", b.best_bid ? fmt(b.best_bid.price, state.selected?.price_decimals ?? 4) : "--", b.best_bid ? money(b.best_bid.notional_usd) : "--"],
    ["Best Ask", b.best_ask ? fmt(b.best_ask.price, state.selected?.price_decimals ?? 4) : "--", b.best_ask ? money(b.best_ask.notional_usd) : "--"],
    ["LLP Share", bidOwner !== undefined && askOwner !== undefined ? `${((bidOwner + askOwner) * 50).toFixed(1)}%` : "--", "insurance owner depth"],
    ...bands.map(row => [`${row.bps} bps`, row.imbalance === null || row.imbalance === undefined ? "--" : `${(row.imbalance * 100).toFixed(1)}%`, `${money(row.bid_notional_usd)} bid / ${money(row.ask_notional_usd)} ask`]),
  ];
  $("liquidity-grid").innerHTML = cells.map(([label, value, note]) => `<div class="info-cell">
    <div class="mini-label">${escapeHtml(label)}</div>
    <strong>${escapeHtml(value)}</strong>
    <div class="muted">${escapeHtml(note)}</div>
  </div>`).join("");
}

function renderFundingTab(m, b, t, f) {
  const rate = f && f.rate !== undefined && f.rate !== null ? `${(Number(f.rate) * 100).toFixed(4)}%` : "--";
  const oi = m.open_interest_usd ? money(m.open_interest_usd) : fmt(m.open_interest, m.size_decimals ?? 4);
  const cells = [
    ["Funding", rate, Number(f?.rate || 0) > 0 ? "longs paying shorts" : Number(f?.rate || 0) < 0 ? "shorts paying longs" : "flat or unavailable"],
    ["Open Interest", oi, "position stock"],
    ["24h Volume", money(m.daily_quote_volume), `${fmt(m.daily_trades_count, 0)} trades`],
    ["Flow", money(t.net_taker_buy_usd), `${t.taker_buy_share === null || t.taker_buy_share === undefined ? "--" : (t.taker_buy_share * 100).toFixed(1) + "%"} taker buy`],
    ["24h Range", `${fmt(m.daily_low, m.price_decimals ?? 4)} / ${fmt(m.daily_high, m.price_decimals ?? 4)}`, `${pct(m.daily_price_change_pct)} change`],
    ["Mark/Mid", b.mid ? fmt(b.mid, m.price_decimals ?? 4) : "--", "from order book"],
  ];
  $("funding-grid").innerHTML = cells.map(([label, value, note]) => `<div class="info-cell">
    <div class="mini-label">${escapeHtml(label)}</div>
    <strong>${escapeHtml(value)}</strong>
    <div class="muted">${escapeHtml(note)}</div>
  </div>`).join("");
}

function renderLiquidationsTab(liq) {
  const rows = liq.rows || [];
  const count = liq.count || rows.length || 0;
  $("liquidation-meta").textContent = `${count} events · ${money(liq.notional_usd || 0)} notional`;
  $("liquidation-bias").textContent = liq.bias || liq.source || "recentTrades liquidation rows";
  setTabCount("liquidations", count, count ? "hot" : "");
  const cells = [
    ["Total", money(liq.notional_usd || 0), `${count} events`],
    ["Longs Forced", money(liq.long_liq_usd || 0), "sell-side liquidation flow"],
    ["Shorts Forced", money(liq.short_liq_usd || 0), "buy-side liquidation flow"],
    ["Bias", liq.bias || "none", liq.source || "public trade tape"],
    ...((liq.clusters || []).slice(0, 4).map(c => [
      `Cluster ${fmt(c.price, state.selected?.price_decimals ?? 4)}`,
      money(c.notional_usd),
      `${c.count} events`,
    ])),
  ];
  $("liquidation-grid").innerHTML = cells.map(([label, value, note]) => `<div class="info-cell">
    <div class="mini-label">${escapeHtml(label)}</div>
    <strong>${escapeHtml(value)}</strong>
    <div class="muted">${escapeHtml(note)}</div>
  </div>`).join("");
  const empty = $("liquidation-empty");
  if (empty) {
    empty.hidden = rows.length > 0;
    empty.innerHTML = rows.length ? "" : `<div><strong>No public liquidation prints in this recent window.</strong><div class="muted">The dedicated liquidation endpoint is account-auth scoped. This read-only dashboard fills this tab only when public recentTrades includes liquidation or deleverage events for ${escapeHtml(state.selected?.symbol || "this ticker")}.</div></div><span class="pill">0 live rows</span>`;
  }
  $("liquidation-rows").innerHTML = rows.map(r => `<tr>
    <td>${escapeHtml((r.time_utc || "").slice(11, 19))}</td>
    <td>${sideChip(r.side)}</td>
    <td>${fmt(r.price, state.selected?.price_decimals ?? 4)}</td>
    <td>${fmt(r.size, state.selected?.size_decimals ?? 4)}</td>
    <td>${money(r.usd_amount)}</td>
    <td>${accountLabel(r.taker_account)}</td>
    <td>${accountLabel(r.maker_account)}</td>
  </tr>`).join("") || `<tr><td colspan="7" class="muted">No liquidation/deleverage rows in the recent public trade window.</td></tr>`;
}

function renderFundingHistory(history) {
  const rows = history.rows || [];
  const s = history.summary || {};
  const rateText = (v) => v === null || v === undefined ? "--" : `${(Number(v) * 100).toFixed(4)}%`;
  $("funding-meta").textContent = `${rows.length} ${history.resolution || ""} funding bars · ${s.bias || "unavailable"}`;
  setTabCount("funding-oi", rows.length);
  $("funding-history-rows").innerHTML = rows.slice().reverse().slice(0, 72).map(row => `<tr>
    <td>${escapeHtml((row.time_utc || "").replace("T", " ").replace("Z", ""))}</td>
    <td class="${cls(row.rate || 0)}">${rateText(row.rate)}</td>
    <td>${escapeHtml(row.direction || "--")}</td>
    <td>${fmt(row.value, 6)}</td>
  </tr>`).join("") || `<tr><td colspan="4" class="muted">No funding history returned for this ticker.</td></tr>`;
}

function renderPoolsTab(pools) {
  const rows = pools.rows || [];
  $("pools-meta").textContent = `${pools.count || rows.length || 0} public pools · ${money(pools.total_asset_value || 0)} value`;
  setTabCount("pools", pools.count || rows.length || 0, rows.length ? "good" : "");
  const top = pools.top_pool || rows[0] || {};
  const cells = [
    ["Total Value", money(pools.total_asset_value || 0), "public pools returned"],
    ["Weighted APY", pools.weighted_apy === null || pools.weighted_apy === undefined ? "--" : `${Number(pools.weighted_apy).toFixed(2)}%`, "value-weighted"],
    ["Top Pool", top.name || "--", money(top.total_asset_value || 0)],
    ["Top APY", top.annual_percentage_yield === null || top.annual_percentage_yield === undefined ? "--" : `${Number(top.annual_percentage_yield).toFixed(2)}%`, top.sharpe_ratio === null || top.sharpe_ratio === undefined ? "Sharpe --" : `Sharpe ${Number(top.sharpe_ratio).toFixed(2)}`],
  ];
  $("pools-grid").innerHTML = cells.map(([label, value, note]) => `<div class="info-cell">
    <div class="mini-label">${escapeHtml(label)}</div>
    <strong>${escapeHtml(value)}</strong>
    <div class="muted">${escapeHtml(note)}</div>
  </div>`).join("");
  $("pool-rows").innerHTML = rows.map(row => `<tr>
    <td><strong>${escapeHtml(row.name || "--")}</strong></td>
    <td>${accountLabel(row.account_index)}</td>
    <td class="${cls(row.annual_percentage_yield || 0)}">${row.annual_percentage_yield === null || row.annual_percentage_yield === undefined ? "--" : Number(row.annual_percentage_yield).toFixed(2) + "%"}</td>
    <td>${row.sharpe_ratio === null || row.sharpe_ratio === undefined ? "--" : Number(row.sharpe_ratio).toFixed(2)}</td>
    <td>${money(row.total_asset_value)}</td>
    <td>${money(row.total_perps_value)}</td>
    <td>${escapeHtml((row.asset_symbols || []).join(", ") || "--")}</td>
  </tr>`).join("") || `<tr><td colspan="7" class="muted">${escapeHtml(pools.error || "No public pools returned.")}</td></tr>`;
}

function renderRwaTab(rwa, market) {
  if (!rwa) {
    $("rwa-meta").textContent = `${market.symbol} is not tagged as RWA/synthetic`;
    setTabCount("rwa", "--");
    $("rwa-grid").innerHTML = `<div class="info-cell"><div class="mini-label">RWA Info</div><strong>Not requested</strong><div class="muted">syntheticSpotInfo is only called for known RWA/index symbols.</div></div>`;
    return;
  }
  if (rwa.error) {
    $("rwa-meta").textContent = "RWA info unavailable";
    setTabCount("rwa", "err", "hot");
    $("rwa-grid").innerHTML = `<div class="info-cell"><div class="mini-label">Error</div><strong>Unavailable</strong><div class="muted">${escapeHtml(rwa.error)}</div></div>`;
    return;
  }
  $("rwa-meta").textContent = `${market.symbol} synthetic feed · ${rwa.source || "unknown source"}`;
  setTabCount("rwa", "on", "good");
  const cells = [
    ["Feed Symbol", rwa.symbol || market.symbol, "syntheticSpotInfo symbol"],
    ["Source", rwa.source || "--", "oracle/source"],
    ["Bps / Day", rwa.bps_per_day === null || rwa.bps_per_day === undefined ? "--" : Number(rwa.bps_per_day).toFixed(4), "carry/expiry adjustment"],
    ["Spot Close", rwa.spot_close_utc || "--", "reported spot close"],
    ["Expiry", rwa.expiry_utc || "--", "reported expiry"],
    ["Market", `${market.market_type} · ${market.market_id}`, market.status || "--"],
  ];
  $("rwa-grid").innerHTML = cells.map(([label, value, note]) => `<div class="info-cell">
    <div class="mini-label">${escapeHtml(label)}</div>
    <strong>${escapeHtml(value)}</strong>
    <div class="muted">${escapeHtml(note)}</div>
  </div>`).join("");
}

function setActiveTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach(panel => {
    panel.classList.toggle("active", panel.id === `${tabName}-panel`);
  });
  if (tabName === "top-traders" && state.selected && !state.traders) {
    loadTraders().catch(err => renderTraders({error: err.message || String(err), rows: []}));
  }
}

function renderBook(id, rows, side) {
  const color = side === "bid" ? "up" : "down";
  const shown = rows.slice(0, 20);
  const max = Math.max(1, ...shown.map(r => Number(r.notional_usd || 0)));
  $(id).innerHTML = shown.map(r => {
    const width = Math.max(4, Math.min(100, Number(r.notional_usd || 0) / max * 100));
    return `<tr class="book-row">
    <td class="${color}"><span>${fmt(r.price, state.selected?.price_decimals ?? 4)}</span></td>
    <td><span>${fmt(r.size, state.selected?.size_decimals ?? 4)}</span></td>
    <td><div class="heat ${side === "bid" ? "bid" : "ask"}" style="width:${width}%"></div><span>${money(r.notional_usd)}</span></td>
  </tr>`;
  }).join("");
}

function renderTrades(id, rows) {
  $(id).innerHTML = rows.slice(0, 40).map(r => `<tr>
    <td class="${r.side === "buy" ? "up" : "down"}">${r.side}</td>
    <td>${fmt(r.price, state.selected?.price_decimals ?? 4)}</td>
    <td>${money(r.usd_amount)}</td>
  </tr>`).join("");
}

function renderTakers(rows) {
  $("takers").innerHTML = rows.map(r => `<tr>
    <td>${String(r.account).slice(0, 6)}…${String(r.account).slice(-3)}</td>
    <td class="${cls(r.net_buy_usd)}">${money(r.net_buy_usd)}</td>
    <td>${money(r.notional_usd)}</td>
  </tr>`).join("");
}

function renderDepth(rows) {
  $("depth").innerHTML = rows.map(r => {
    const im = r.imbalance;
    const side = im === null || im === undefined ? "muted" : im >= 0 ? "up" : "down";
    return `<div class="depth-cell">
      <strong>${r.bps} bps</strong>
      <div class="${side}">${im === null || im === undefined ? "--" : (im * 100).toFixed(1) + "%"}</div>
      <div class="muted">${money(r.bid_notional_usd)} bid</div>
      <div class="muted">${money(r.ask_notional_usd)} ask</div>
    </div>`;
  }).join("");
}

function renderPositioning(p) {
  const score = Number(p.score ?? 0);
  $("score").textContent = p.score === undefined ? "--" : score.toFixed(1);
  $("score").className = "score " + cls(score);
  $("bias").textContent = p.label || "mixed";
  const width = Math.max(0, Math.min(100, 50 + score / 2));
  $("score-bar").style.width = `${width}%`;
  $("score-bar").style.background = score > 20 ? "var(--green)" : score < -20 ? "var(--red)" : "var(--yellow)";
  $("notes").innerHTML = (p.notes || []).map(n => `<li>${escapeHtml(n)}</li>`).join("");
}

function renderChart(candles, trades) {
  const canvas = $("chart");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(240, Math.floor(rect.height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#07101a";
  ctx.fillRect(0, 0, w, h);
  const rows = candles.length ? candles : trades.map(t => ({o:t.price, h:t.price, l:t.price, c:t.price}));
  const vals = rows.flatMap(r => [r.h, r.l, r.c, r.o].filter(v => v !== null && v !== undefined));
  if (!vals.length) {
    ctx.fillStyle = "#7e8da3";
    ctx.fillText("No candle data", 18, 28);
    return;
  }
  const min = Math.min(...vals), max = Math.max(...vals);
  const pad = Math.max((max - min) * 0.08, Math.abs(max) * 0.0004, 1e-9);
  const lo = min - pad, hi = max + pad;
  const x = (i) => 36 + i * ((w - 56) / Math.max(1, rows.length - 1));
  const y = (v) => 18 + (hi - v) / (hi - lo) * (h - 42);
  ctx.strokeStyle = "#162130";
  ctx.lineWidth = 1;
  for (let i=0; i<5; i++) {
    const yy = 18 + i * ((h - 42) / 4);
    ctx.beginPath(); ctx.moveTo(36, yy); ctx.lineTo(w - 10, yy); ctx.stroke();
  }
  const cw = Math.max(2, Math.min(8, (w - 56) / Math.max(1, rows.length) * 0.55));
  rows.forEach((r, i) => {
    const xx = x(i);
    const up = Number(r.c) >= Number(r.o);
    ctx.strokeStyle = up ? "#39d98a" : "#ff5c7a";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath(); ctx.moveTo(xx, y(r.h)); ctx.lineTo(xx, y(r.l)); ctx.stroke();
    const top = y(Math.max(r.o, r.c));
    const bot = y(Math.min(r.o, r.c));
    ctx.fillRect(xx - cw / 2, top, cw, Math.max(1, bot - top));
  });
  ctx.fillStyle = "#7e8da3";
  ctx.font = "11px Inter, sans-serif";
  ctx.fillText(fmt(hi, state.selected?.price_decimals ?? 4), 4, 18);
  ctx.fillText(fmt(lo, state.selected?.price_decimals ?? 4), 4, h - 12);
  $("chart-meta").textContent = `${rows.length} bars`;
}

function connectWS() {
  if (!state.selected) return;
  if (state.ws) {
    try { state.ws.close(); } catch (e) {}
  }
  clearTimeout(state.reconnectTimer);
  const ws = new WebSocket("wss://mainnet.zklighter.elliot.ai/stream?readonly=true");
  state.ws = ws;
  ws.onopen = () => {
    $("ws-dot").className = "status-dot live";
    $("ws-label").textContent = "LIVE";
    const id = state.selected.market_id;
    ws.send(JSON.stringify({type:"subscribe", channel:`market_stats/${id}`}));
    ws.send(JSON.stringify({type:"subscribe", channel:`ticker/${id}`}));
    ws.send(JSON.stringify({type:"subscribe", channel:`trade/${id}`}));
  };
  ws.onclose = () => {
    $("ws-dot").className = "status-dot";
    $("ws-label").textContent = "REST";
    state.reconnectTimer = setTimeout(connectWS, 5000);
  };
  ws.onerror = () => {};
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (e) { return; }
    if (!state.snapshot) return;
    const channel = String(msg.channel || "");
    if (channel && state.selected && !channel.endsWith(`:${state.selected.market_id}`)) return;
    if (msg.type === "update/market_stats" || msg.type === "subscribed/market_stats") {
      const ms = msg.market_stats || {};
      state.snapshot.market.last_trade_price = Number(ms.last_trade_price ?? state.snapshot.market.last_trade_price);
      state.snapshot.market.open_interest_usd = Number(ms.open_interest ?? state.snapshot.market.open_interest_usd);
      state.snapshot.market.daily_quote_volume = Number(ms.daily_quote_token_volume ?? state.snapshot.market.daily_quote_volume);
      state.snapshot.market.daily_price_change_pct = Number(ms.daily_price_change ?? state.snapshot.market.daily_price_change_pct);
      state.snapshot.funding = {rate: Number(ms.current_funding_rate ?? ms.funding_rate ?? 0)};
      $("last").textContent = fmt(state.snapshot.market.last_trade_price, state.selected.price_decimals ?? 4);
      $("oi").textContent = money(state.snapshot.market.open_interest_usd);
      $("volume").textContent = money(state.snapshot.market.daily_quote_volume);
      $("funding").textContent = `${(Number(state.snapshot.funding.rate) * 100).toFixed(4)}%`;
    }
    if (msg.type === "update/ticker" && msg.ticker) {
      const a = msg.ticker.a || {}, b = msg.ticker.b || {};
      const ap = Number(a.price), bp = Number(b.price);
      if (ap && bp) {
        const mid = (ap + bp) / 2;
        $("mark").textContent = fmt(mid, state.selected.price_decimals ?? 4);
        $("spread").textContent = `${fmt(ap - bp, state.selected.price_decimals ?? 4)} / ${fmt((ap - bp) / mid * 10000, 2)} bps`;
      }
    }
    if (msg.type === "update/trade" && Array.isArray(msg.trades) && msg.trades.length) {
      loadSnapshot().catch(() => {});
    }
  };
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;', "'":'&#039;'}[ch]));
}

$("search").addEventListener("input", renderMarkets);
$("type-filter").addEventListener("change", renderMarkets);
$("status-filter").addEventListener("change", renderMarkets);
$("resolution").addEventListener("change", loadSnapshot);
$("refresh").addEventListener("click", loadSnapshot);
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
});
window.addEventListener("resize", () => state.snapshot && renderChart((state.snapshot.candles || {}).rows || [], (state.snapshot.trades || {}).rows || []));
setInterval(() => loadSnapshot().catch(() => {}), 30000);

loadMarkets().catch(err => {
  $("error").textContent = err.message || String(err);
  $("error").className = "err show";
});
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
