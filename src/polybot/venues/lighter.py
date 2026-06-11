"""Read-only Lighter venue adapter.

Phase A deliberately exposes only account and market read methods. There are
no order submission, cancellation, withdrawal, transfer, or API-key helpers in
this module.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from polybot.autotrade.config import AutotradeConfig, ReadOnlyConfigError
from polybot.venues.models import (
    AccountSnapshot,
    FillSnapshot,
    FundingSnapshot,
    OpenOrderSnapshot,
    OrderBookTop,
    PositionSnapshot,
    VenueMarket,
)


class LighterReadOnlyError(RuntimeError):
    """Raised when a read-only Lighter call cannot be normalized."""


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _dump(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump()
        except TypeError:
            return value.model_dump(mode="python")
    return {}


def _get(value: Any, *names: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, dict):
        for name in names:
            if name in value:
                return value[name]
        extra = value.get("additional_properties")
        if isinstance(extra, dict):
            for name in names:
                if name in extra:
                    return extra[name]
        return default
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    dumped = _dump(value)
    if dumped:
        return _get(dumped, *names, default=default)
    return default


def _items(value: Any, *names: str) -> list[Any]:
    raw = _get(value, *names, default=[])
    if raw is None:
        return []
    return list(raw)


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _timestamp_ms(value: Any) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        numeric = int(value)
        if numeric >= 1_000_000_000_000:
            return numeric
        if numeric >= 1_000_000_000:
            return numeric * 1000
        return numeric
    if isinstance(value, str):
        try:
            return _timestamp_ms(float(value))
        except ValueError:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
            return int(parsed.timestamp() * 1000)
    return None


def _spread_bps(best_bid: float | None, best_ask: float | None) -> float | None:
    if best_bid is None or best_ask is None:
        return None
    mid = (best_bid + best_ask) / 2.0
    if mid <= 0:
        return None
    return (best_ask - best_bid) / mid * 10_000.0


def _decimal_step(decimals: Any) -> float | None:
    count = _int_or_none(decimals)
    if count is None or count < 0:
        return None
    return 10 ** (-count)


def _auth_header(token: str | None) -> str | None:
    if not token:
        return None
    stripped = token.strip()
    if stripped.lower().startswith("bearer "):
        return stripped
    return f"Bearer {stripped}"


def _margin_mode(value: Any) -> str | None:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"cross", "cross_margin", "1"}:
            return "cross"
        if raw in {"isolated", "isolated_margin", "0"}:
            return "isolated"
        return raw or None
    numeric = _int_or_none(value)
    if numeric == 1:
        return "cross"
    if numeric == 0:
        return "isolated"
    return str(value)


def _side_from_position(position: Any) -> str | None:
    sign = _int_or_none(_get(position, "sign"))
    size = _float_or_none(_get(position, "position", "size"))
    if sign is not None:
        if sign > 0:
            return "long"
        if sign < 0:
            return "short"
    if size is not None:
        if size > 0:
            return "long"
        if size < 0:
            return "short"
        return "flat"
    return None


def _side_from_order(order: Any) -> str | None:
    side = _get(order, "side")
    if side:
        return str(side).lower()
    is_ask = _get(order, "is_ask")
    if isinstance(is_ask, bool):
        return "sell" if is_ask else "buy"
    return None


class LighterReadOnlyAdapter:
    """Narrow read-only adapter over the official ``lighter`` package."""

    venue = "lighter"

    def __init__(
        self,
        *,
        account_index: int | None,
        read_only_token: str | None,
        base_url: str | None = None,
        order_api: Any | None = None,
        account_api: Any | None = None,
        funding_api: Any | None = None,
        request_timeout_s: float = 15.0,
        require_auth: bool = True,
    ) -> None:
        if require_auth and not read_only_token:
            raise ReadOnlyConfigError("missing LIGHTER_READ_ONLY_TOKEN for read-only Lighter adapter")
        if require_auth and account_index is None:
            raise ReadOnlyConfigError("missing LIGHTER_ACCOUNT_INDEX for read-only Lighter adapter")
        self.account_index = account_index
        self.read_only_token = read_only_token
        self._authorization = _auth_header(read_only_token)
        self._request_timeout_s = request_timeout_s
        self._markets_by_symbol: dict[str, VenueMarket] = {}
        self._markets_by_id: dict[str, VenueMarket] = {}

        if order_api is not None and account_api is not None and funding_api is not None:
            self.order_api = order_api
            self.account_api = account_api
            self.funding_api = funding_api
        else:
            self.order_api, self.account_api, self.funding_api = self._build_sdk_apis(base_url)

    @classmethod
    def from_config(cls, config: AutotradeConfig) -> "LighterReadOnlyAdapter":
        return cls(
            account_index=config.lighter_account_index,
            read_only_token=config.lighter_read_only_token,
            base_url=config.lighter_base_url,
            request_timeout_s=config.request_timeout_s,
        )

    def _build_sdk_apis(self, base_url: str | None) -> tuple[Any, Any, Any]:
        from lighter import AccountApi, ApiClient, Configuration, FundingApi, OrderApi

        configuration = Configuration(host=base_url) if base_url else Configuration()
        api_client = ApiClient(
            configuration,
            header_name="Authorization" if self._authorization else None,
            header_value=self._authorization,
        )
        return OrderApi(api_client), AccountApi(api_client), FundingApi(api_client)

    def load_markets(self) -> list[VenueMarket]:
        response = self.order_api.order_books(_request_timeout=self._request_timeout_s)
        received_at_ms = _now_ms()
        markets = [self._normalize_market(item, received_at_ms) for item in _items(response, "order_books")]
        self._markets_by_symbol = {market.symbol.upper(): market for market in markets}
        self._markets_by_id = {str(market.market_id): market for market in markets}
        return markets

    def get_account_snapshot(self) -> AccountSnapshot:
        account = self._load_account()
        positions = _items(account, "positions")
        nonzero_positions = [
            pos for pos in positions
            if (_float_or_none(_get(pos, "position", "size")) or 0.0) != 0.0
        ]
        event_time_ms = _timestamp_ms(_get(account, "transaction_time", "updated_at", "timestamp"))
        received_at_ms = _now_ms()
        account_value = _float_or_none(_get(account, "total_asset_value", "portfolio_value", "collateral"))
        margin_mode = None
        if positions:
            margin_mode = _margin_mode(_get(positions[0], "margin_mode"))
        return AccountSnapshot(
            venue=self.venue,
            account_index=_int_or_none(_get(account, "account_index", "index")) or self.account_index,
            equity_usd=account_value,
            free_collateral_usd=_float_or_none(_get(account, "available_balance", "free_collateral")),
            margin_used_usd=_float_or_none(_get(account, "margin_usage", "margin_used")),
            unrealized_pnl_usd=sum(
                _float_or_none(_get(pos, "unrealized_pnl")) or 0.0 for pos in positions
            ) if positions else None,
            realized_pnl_today_usd=None,
            positions_count=len(nonzero_positions),
            open_orders_count=_int_or_none(_get(account, "pending_order_count", "open_orders_count")),
            event_time_ms=event_time_ms,
            received_at_ms=received_at_ms,
            margin_mode=margin_mode,
            account_value_usd=account_value,
            initial_margin_requirement_usd=None,
            maintenance_margin_requirement_usd=None,
            close_out_margin_requirement_usd=None,
            margin_health_ratio=None,
            cross_margin_enabled=margin_mode == "cross" if margin_mode else None,
        )

    def get_positions(self) -> list[PositionSnapshot]:
        account = self._load_account()
        received_at_ms = _now_ms()
        snapshots: list[PositionSnapshot] = []
        for position in _items(account, "positions"):
            margin_mode = _margin_mode(_get(position, "margin_mode"))
            snapshots.append(
                PositionSnapshot(
                    venue=self.venue,
                    symbol=str(_get(position, "symbol", default="")).upper(),
                    side=_side_from_position(position),
                    size=_float_or_none(_get(position, "position", "size")),
                    notional_usd=_float_or_none(_get(position, "position_value", "notional_usd")),
                    entry_price=_float_or_none(_get(position, "avg_entry_price", "entry_price")),
                    mark_price=_float_or_none(_get(position, "mark_price")),
                    liquidation_price=_float_or_none(_get(position, "liquidation_price")),
                    unrealized_pnl_usd=_float_or_none(_get(position, "unrealized_pnl")),
                    leverage=None,
                    updated_at_ms=_timestamp_ms(_get(position, "updated_at", "transaction_time")),
                    event_time_ms=_timestamp_ms(_get(position, "transaction_time", "timestamp")),
                    received_at_ms=received_at_ms,
                    margin_mode=margin_mode,
                    account_value_usd=None,
                    initial_margin_requirement_usd=None,
                    maintenance_margin_requirement_usd=None,
                    close_out_margin_requirement_usd=None,
                    margin_health_ratio=None,
                    cross_margin_enabled=margin_mode == "cross" if margin_mode else None,
                )
            )
        return snapshots

    def get_open_orders(self, symbols: Sequence[str] | None = None) -> list[OpenOrderSnapshot]:
        if self.account_index is None:
            raise ReadOnlyConfigError("LIGHTER_ACCOUNT_INDEX is required for open orders")
        selected_markets = self._selected_markets(symbols)
        orders: list[OpenOrderSnapshot] = []
        for market in selected_markets:
            response = self.order_api.account_active_orders(
                account_index=self.account_index,
                market_id=int(market.market_id),
                authorization=self._authorization,
                auth=self._authorization,
                _request_timeout=self._request_timeout_s,
            )
            received_at_ms = _now_ms()
            for order in _items(response, "orders"):
                orders.append(self._normalize_open_order(order, market, received_at_ms))
        return orders

    def get_recent_fills(self, since_ms: int | None = None) -> list[FillSnapshot]:
        if self.account_index is None:
            raise ReadOnlyConfigError("LIGHTER_ACCOUNT_INDEX is required for fills")
        response = self.order_api.trades(
            sort_by="timestamp",
            limit=100,
            account_index=self.account_index,
            sort_dir="desc",
            authorization=self._authorization,
            auth=self._authorization,
            _request_timeout=self._request_timeout_s,
        )
        received_at_ms = _now_ms()
        fills: list[FillSnapshot] = []
        for trade in _items(response, "trades"):
            event_time_ms = _timestamp_ms(_get(trade, "timestamp", "transaction_time"))
            if since_ms is not None and event_time_ms is not None and event_time_ms < since_ms:
                continue
            fills.append(self._normalize_fill(trade, received_at_ms, event_time_ms))
        return fills

    def get_funding(self, symbol: str) -> FundingSnapshot:
        response = self.funding_api.funding_rates(_request_timeout=self._request_timeout_s)
        requested = symbol.upper()
        for item in _items(response, "funding_rates"):
            item_symbol = str(_get(item, "symbol", default="")).upper()
            if item_symbol == requested:
                return FundingSnapshot(
                    venue=self.venue,
                    symbol=item_symbol,
                    market_id=_get(item, "market_id"),
                    funding_rate=_float_or_none(_get(item, "rate", "funding_rate")),
                    event_time_ms=_timestamp_ms(_get(item, "timestamp", "transaction_time")),
                    received_at_ms=_now_ms(),
                )
        raise LighterReadOnlyError(f"funding not found for symbol {requested}")

    def get_orderbook_top(self, symbol: str) -> OrderBookTop:
        market = self._market_for_symbol(symbol)
        response = self.order_api.order_book_orders(
            market_id=int(market.market_id),
            limit=1,
            _request_timeout=self._request_timeout_s,
        )
        received_at_ms = _now_ms()
        bids = _items(response, "bids")
        asks = _items(response, "asks")
        best_bid = _float_or_none(_get(bids[0], "price")) if bids else None
        best_ask = _float_or_none(_get(asks[0], "price")) if asks else None
        bid_size = _float_or_none(_get(bids[0], "remaining_base_amount", "size")) if bids else None
        ask_size = _float_or_none(_get(asks[0], "remaining_base_amount", "size")) if asks else None
        event_time_ms = None
        if bids:
            event_time_ms = _timestamp_ms(_get(bids[0], "transaction_time", "timestamp"))
        if event_time_ms is None and asks:
            event_time_ms = _timestamp_ms(_get(asks[0], "transaction_time", "timestamp"))
        return OrderBookTop(
            venue=self.venue,
            symbol=market.symbol,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_size=bid_size,
            ask_size=ask_size,
            spread_bps=_spread_bps(best_bid, best_ask),
            event_time_ms=event_time_ms,
            received_at_ms=received_at_ms,
        )

    def _load_account(self) -> Any:
        if self.account_index is None:
            raise ReadOnlyConfigError("LIGHTER_ACCOUNT_INDEX is required for account reads")
        response = self.account_api.account(
            by="index",
            value=str(self.account_index),
            _request_timeout=self._request_timeout_s,
        )
        accounts = _items(response, "accounts")
        if accounts:
            return accounts[0]
        return response

    def _selected_markets(self, symbols: Sequence[str] | None) -> Iterable[VenueMarket]:
        if not self._markets_by_symbol:
            self.load_markets()
        if symbols is None:
            return list(self._markets_by_symbol.values())
        return [self._market_for_symbol(symbol) for symbol in symbols]

    def _market_for_symbol(self, symbol: str) -> VenueMarket:
        if not self._markets_by_symbol:
            self.load_markets()
        requested = symbol.upper()
        market = self._markets_by_symbol.get(requested) or self._markets_by_id.get(requested)
        if market is None:
            raise LighterReadOnlyError(f"market not found for symbol {requested}")
        return market

    def _normalize_market(self, item: Any, received_at_ms: int) -> VenueMarket:
        symbol = str(_get(item, "symbol", default="")).upper()
        market_id = _get(item, "market_id", default=symbol)
        base = symbol.split("-")[0] if symbol else None
        return VenueMarket(
            venue=self.venue,
            symbol=symbol,
            market_id=market_id,
            base=base,
            quote="USD",
            status=_get(item, "status"),
            min_order_notional_usd=_float_or_none(_get(item, "min_quote_amount", "min_order_notional_usd")),
            price_tick=_decimal_step(_get(item, "supported_price_decimals", "price_decimals")),
            size_step=_decimal_step(_get(item, "supported_size_decimals", "size_decimals")),
            max_leverage=_float_or_none(_get(item, "max_leverage")),
            updated_at_ms=_timestamp_ms(_get(item, "updated_at", "transaction_time")),
            received_at_ms=received_at_ms,
            margin_mode=None,
            cross_margin_enabled=None,
        )

    def _normalize_open_order(
        self,
        order: Any,
        market: VenueMarket,
        received_at_ms: int,
    ) -> OpenOrderSnapshot:
        order_id = str(_get(order, "order_id", "order_index", default=""))
        return OpenOrderSnapshot(
            venue=self.venue,
            order_id=order_id,
            symbol=market.symbol,
            side=_side_from_order(order),
            price=_float_or_none(_get(order, "price")),
            size=_float_or_none(_get(order, "initial_base_amount", "base_size")),
            remaining_size=_float_or_none(_get(order, "remaining_base_amount")),
            status=_get(order, "status"),
            order_type=_get(order, "type"),
            reduce_only=_get(order, "reduce_only"),
            event_time_ms=_timestamp_ms(_get(order, "timestamp", "created_at", "transaction_time")),
            received_at_ms=received_at_ms,
        )

    def _normalize_fill(
        self,
        trade: Any,
        received_at_ms: int,
        event_time_ms: int | None,
    ) -> FillSnapshot:
        market_id = str(_get(trade, "market_id", default=""))
        market = self._markets_by_id.get(market_id)
        ask_account = _int_or_none(_get(trade, "ask_account_id"))
        bid_account = _int_or_none(_get(trade, "bid_account_id"))
        side = None
        if self.account_index is not None:
            if ask_account == self.account_index:
                side = "sell"
            elif bid_account == self.account_index:
                side = "buy"
        liquidity = None
        if self.account_index is not None:
            is_maker_ask = _get(trade, "is_maker_ask")
            if ask_account == self.account_index and isinstance(is_maker_ask, bool):
                liquidity = "maker" if is_maker_ask else "taker"
            elif bid_account == self.account_index and isinstance(is_maker_ask, bool):
                liquidity = "taker" if is_maker_ask else "maker"
        fee = _float_or_none(_get(trade, "maker_fee" if liquidity == "maker" else "taker_fee"))
        return FillSnapshot(
            venue=self.venue,
            fill_id=str(_get(trade, "trade_id", "tx_hash", default="")),
            order_id=str(_get(trade, "ask_id", "bid_id", default="")) or None,
            symbol=market.symbol if market else None,
            side=side,
            price=_float_or_none(_get(trade, "price")),
            size=_float_or_none(_get(trade, "size")),
            fee_usd=fee,
            liquidity=liquidity,
            event_time_ms=event_time_ms,
            received_at_ms=received_at_ms,
        )


__all__ = ["LighterReadOnlyAdapter", "LighterReadOnlyError"]
