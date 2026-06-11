from __future__ import annotations

import os
from pathlib import Path

from hyperliquid_mm.config.settings import RiskLimits
from hyperliquid_mm.data.schemas import MarketFeatures, QuoteDecision, RiskCheck, now_ms
from hyperliquid_mm.risk.limits import RollingCounter


class RiskEngine:
    def __init__(self, limits: RiskLimits, *, kill_switch_file: str = "KILL_SWITCH") -> None:
        self.limits = limits
        self.kill_switch_file = Path(kill_switch_file)
        self.orders = RollingCounter(60_000)
        self.cancels = RollingCounter(60_000)

    def evaluate(
        self,
        *,
        features: MarketFeatures,
        quote: QuoteDecision,
        daily_pnl: float,
        drawdown: float,
        at_ms: int | None = None,
    ) -> RiskCheck:
        timestamp_ms = at_ms or now_ms()
        reasons: list[str] = []

        if _kill_switch_env_enabled() or self.kill_switch_file.exists():
            reasons.append("kill_switch_active")
        if features.data_age_ms(timestamp_ms) > self.limits.max_stale_data_ms:
            reasons.append("stale_market_data")
        if features.spread_bps > self.limits.max_spread_bps:
            reasons.append("spread_too_wide")
        if features.spread_bps < self.limits.min_spread_bps:
            reasons.append("spread_too_narrow")
        if features.depth_notional < self.limits.min_depth_notional:
            reasons.append("insufficient_depth")
        if abs(features.current_inventory_notional) > self.limits.max_position_notional:
            reasons.append("max_position_notional_exceeded")
        if quote.quote_notional > self.limits.max_order_size_notional:
            reasons.append("max_order_size_exceeded")
        if abs(quote.inventory_skew_bps) > self.limits.max_inventory_skew_bps:
            reasons.append("max_inventory_skew_exceeded")
        if daily_pnl <= -self.limits.max_daily_loss:
            reasons.append("max_daily_loss_exceeded")
        if drawdown >= self.limits.max_drawdown:
            reasons.append("max_drawdown_exceeded")
        if self.orders.count(timestamp_ms) >= self.limits.max_orders_per_minute:
            reasons.append("max_orders_per_minute_exceeded")
        if self.cancels.count(timestamp_ms) >= self.limits.max_cancel_rate_per_minute:
            reasons.append("max_cancel_rate_exceeded")

        return RiskCheck(allowed=not reasons, reasons=reasons)

    def record_order(self, timestamp_ms: int | None = None) -> None:
        self.orders.add(timestamp_ms or now_ms())

    def record_cancel(self, timestamp_ms: int | None = None) -> None:
        self.cancels.add(timestamp_ms or now_ms())


def _kill_switch_env_enabled() -> bool:
    for name in ("HL_MM_KILL_SWITCH", "HYPERLIQUID_MM_KILL_SWITCH"):
        raw = os.getenv(name)
        if raw and raw.strip().lower() in {"1", "true", "yes", "on"}:
            return True
    return False
