from __future__ import annotations

from hyperliquid_mm.config.settings import StrategyConfig
from hyperliquid_mm.data.schemas import MarketFeatures


def compute_fair_value(features: MarketFeatures, strategy: StrategyConfig) -> float:
    adjustment_bps = (
        features.orderbook_imbalance * strategy.orderbook_imbalance_weight_bps
        + features.recent_trade_imbalance * strategy.trade_flow_weight_bps
    )
    return features.mid * (1.0 + adjustment_bps / 10_000.0)
