"""Normalized read-only venue data models."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class VenueMarket:
    venue: str
    symbol: str
    market_id: str | int
    base: str | None = None
    quote: str | None = None
    status: str | None = None
    min_order_notional_usd: float | None = None
    price_tick: float | None = None
    size_step: float | None = None
    max_leverage: float | None = None
    updated_at_ms: int | None = None
    received_at_ms: int | None = None
    margin_mode: str | None = None
    cross_margin_enabled: bool | None = None


@dataclass(slots=True)
class OrderBookTop:
    venue: str
    symbol: str
    best_bid: float | None
    best_ask: float | None
    bid_size: float | None
    ask_size: float | None
    spread_bps: float | None
    event_time_ms: int | None
    received_at_ms: int
    source: str = "rest"


@dataclass(slots=True)
class AccountSnapshot:
    venue: str
    account_index: int | None
    equity_usd: float | None
    free_collateral_usd: float | None
    margin_used_usd: float | None
    unrealized_pnl_usd: float | None
    realized_pnl_today_usd: float | None
    positions_count: int | None
    open_orders_count: int | None
    event_time_ms: int | None
    received_at_ms: int
    source: str = "rest"
    margin_mode: str | None = None
    account_value_usd: float | None = None
    initial_margin_requirement_usd: float | None = None
    maintenance_margin_requirement_usd: float | None = None
    close_out_margin_requirement_usd: float | None = None
    margin_health_ratio: float | None = None
    cross_margin_enabled: bool | None = None


@dataclass(slots=True)
class PositionSnapshot:
    venue: str
    symbol: str
    side: str | None
    size: float | None
    notional_usd: float | None
    entry_price: float | None
    mark_price: float | None
    liquidation_price: float | None
    unrealized_pnl_usd: float | None
    leverage: float | None
    updated_at_ms: int | None
    event_time_ms: int | None = None
    received_at_ms: int | None = None
    source: str = "rest"
    margin_mode: str | None = None
    account_value_usd: float | None = None
    initial_margin_requirement_usd: float | None = None
    maintenance_margin_requirement_usd: float | None = None
    close_out_margin_requirement_usd: float | None = None
    margin_health_ratio: float | None = None
    cross_margin_enabled: bool | None = None


@dataclass(slots=True)
class FundingSnapshot:
    venue: str
    symbol: str
    market_id: str | int | None
    funding_rate: float | None
    event_time_ms: int | None
    received_at_ms: int
    source: str = "rest"


@dataclass(slots=True)
class OpenOrderSnapshot:
    venue: str
    order_id: str
    symbol: str | None
    side: str | None
    price: float | None
    size: float | None
    remaining_size: float | None
    status: str | None
    order_type: str | None
    reduce_only: bool | None
    event_time_ms: int | None
    received_at_ms: int
    source: str = "rest"


@dataclass(slots=True)
class FillSnapshot:
    venue: str
    fill_id: str
    order_id: str | None
    symbol: str | None
    side: str | None
    price: float | None
    size: float | None
    fee_usd: float | None
    liquidity: str | None
    event_time_ms: int | None
    received_at_ms: int
    source: str = "rest"
