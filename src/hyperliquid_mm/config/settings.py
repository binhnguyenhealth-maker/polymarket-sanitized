from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class EndpointsConfig(StrictModel):
    ws_url: str = "wss://api.hyperliquid.xyz/ws"
    info_url: str = "https://api.hyperliquid.xyz/info"
    exchange_url: str = "https://api.hyperliquid.xyz/exchange"
    reconnect_backoff_seconds: float = Field(default=2.0, gt=0.0)
    request_timeout_seconds: float = Field(default=10.0, gt=0.0)


class RiskLimits(StrictModel):
    max_position_notional: float = Field(default=1_000.0, gt=0.0)
    max_inventory_skew_bps: float = Field(default=25.0, ge=0.0)
    max_daily_loss: float = Field(default=100.0, gt=0.0)
    max_drawdown: float = Field(default=150.0, gt=0.0)
    max_order_size_notional: float = Field(default=100.0, gt=0.0)
    max_orders_per_minute: int = Field(default=60, gt=0)
    max_cancel_rate_per_minute: int = Field(default=120, gt=0)
    max_stale_data_ms: int = Field(default=2_000, gt=0)
    max_spread_bps: float = Field(default=25.0, gt=0.0)
    min_spread_bps: float = Field(default=0.05, gt=0.0)
    min_depth_notional: float = Field(default=25_000.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_spread_bounds(self) -> "RiskLimits":
        if self.max_spread_bps <= self.min_spread_bps:
            raise ValueError("max_spread_bps must be greater than min_spread_bps")
        return self


class StrategyConfig(StrictModel):
    base_quote_width_bps: float = Field(default=4.0, gt=0.0)
    volatility_width_multiplier: float = Field(default=1.5, ge=0.0)
    adverse_selection_width_bps: float = Field(default=4.0, ge=0.0)
    orderbook_imbalance_weight_bps: float = Field(default=1.5, ge=0.0)
    trade_flow_weight_bps: float = Field(default=1.0, ge=0.0)
    inventory_penalty_bps: float = Field(default=12.0, ge=0.0)
    base_order_size_notional: float = Field(default=50.0, gt=0.0)
    min_order_size_notional: float = Field(default=10.0, gt=0.0)
    min_quote_size_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    volatility_size_cutoff_bps: float = Field(default=20.0, gt=0.0)
    depth_levels: int = Field(default=5, gt=0)
    trade_flow_window_seconds: float = Field(default=30.0, gt=0.0)
    volatility_window_observations: int = Field(default=120, gt=2)
    price_decimals: int = Field(default=1, ge=0, le=8)


class ExecutionConfig(StrictModel):
    mode: Literal["paper", "shadow", "live"] = "paper"
    enable_live_trading: bool = False
    env_live_trading_enabled: bool = False
    kill_switch_file: str = "KILL_SWITCH"
    maker_fee_bps: float = -0.1
    max_order_age_ms: int = Field(default=5_000, gt=0)

    @property
    def live_trading_allowed(self) -> bool:
        return self.mode == "live" and self.enable_live_trading and self.env_live_trading_enabled


class StorageConfig(StrictModel):
    sqlite_path: str = "data/hyperliquid_mm/paper.sqlite3"


class AppConfig(StrictModel):
    symbols: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    endpoints: EndpointsConfig = Field(default_factory=EndpointsConfig)
    risk: RiskLimits = Field(default_factory=RiskLimits)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @field_validator("symbols")
    @classmethod
    def _validate_symbols(cls, value: list[str]) -> list[str]:
        symbols = [symbol.strip().upper() for symbol in value if symbol.strip()]
        if not symbols:
            raise ValueError("at least one symbol is required")
        unsupported = sorted(set(symbols) - {"BTC", "ETH"})
        if unsupported:
            raise ValueError(f"MVP supports BTC and ETH only, got: {', '.join(unsupported)}")
        return symbols


def load_config(
    path: str | Path = "config.yaml",
    *,
    mode: str | None = None,
    symbols: list[str] | None = None,
) -> AppConfig:
    load_dotenv()
    config_path = Path(path)
    raw: dict[str, object] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a YAML object")

    endpoints = dict(raw.get("endpoints") or {})
    endpoint_env = {
        "ws_url": "HYPERLIQUID_WS_URL",
        "info_url": "HYPERLIQUID_INFO_URL",
        "exchange_url": "HYPERLIQUID_EXCHANGE_URL",
    }
    for key, env_name in endpoint_env.items():
        if os.getenv(env_name):
            endpoints[key] = os.environ[env_name]
    raw["endpoints"] = endpoints

    execution = dict(raw.get("execution") or {})
    if mode is not None:
        execution["mode"] = mode
    execution["env_live_trading_enabled"] = _env_bool("ENABLE_LIVE_TRADING")
    raw["execution"] = execution

    if symbols:
        raw["symbols"] = symbols

    return AppConfig.model_validate(raw)
