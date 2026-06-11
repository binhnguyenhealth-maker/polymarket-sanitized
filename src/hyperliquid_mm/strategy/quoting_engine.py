from __future__ import annotations

from hyperliquid_mm.config.settings import RiskLimits, StrategyConfig
from hyperliquid_mm.data.schemas import MarketFeatures, QuoteDecision, now_ms
from hyperliquid_mm.features.inventory_features import inventory_ratio
from hyperliquid_mm.strategy.fair_value import compute_fair_value
from hyperliquid_mm.strategy.inventory_skew import compute_inventory_skew


class QuotingEngine:
    def __init__(self, strategy: StrategyConfig, risk: RiskLimits, *, cancel_after_ms: int = 5_000) -> None:
        self.strategy = strategy
        self.risk = risk
        self.cancel_after_ms = cancel_after_ms

    def generate(self, features: MarketFeatures) -> QuoteDecision:
        fair_value = compute_fair_value(features, self.strategy)
        skew, skew_bps = compute_inventory_skew(
            fair_value,
            features.current_inventory_notional,
            max_position_notional=self.risk.max_position_notional,
            inventory_penalty_bps=self.strategy.inventory_penalty_bps,
        )
        quote_width_bps = self._quote_width_bps(features)
        half_spread = fair_value * quote_width_bps / 20_000.0

        bid = fair_value - half_spread - skew
        ask = fair_value + half_spread - skew
        bid, ask = self._round_bid_ask(bid, ask)
        notional = self._quote_notional(features)

        return QuoteDecision(
            timestamp_ms=now_ms(),
            coin=features.coin,
            bid_quote=bid,
            ask_quote=ask,
            quote_size=notional / fair_value,
            quote_notional=notional,
            fair_value=fair_value,
            half_spread=half_spread,
            quote_width_bps=quote_width_bps,
            inventory_skew=skew,
            inventory_skew_bps=skew_bps,
            cancel_after_ms=self.cancel_after_ms,
        )

    def _quote_width_bps(self, features: MarketFeatures) -> float:
        adverse = abs(features.recent_trade_imbalance) * self.strategy.adverse_selection_width_bps
        volatility = features.volatility_bps * self.strategy.volatility_width_multiplier
        return max(
            self.risk.min_spread_bps,
            self.strategy.base_quote_width_bps,
            features.spread_bps,
            self.strategy.base_quote_width_bps + adverse + volatility,
        )

    def _quote_notional(self, features: MarketFeatures) -> float:
        inv_ratio = abs(
            inventory_ratio(features.current_inventory_notional, self.risk.max_position_notional)
        )
        vol_ratio = min(1.0, features.volatility_bps / self.strategy.volatility_size_cutoff_bps)
        shrink = max(
            self.strategy.min_quote_size_fraction,
            1.0 - 0.5 * inv_ratio - 0.4 * vol_ratio,
        )
        notional = self.strategy.base_order_size_notional * shrink
        notional = min(notional, self.risk.max_order_size_notional)
        return max(self.strategy.min_order_size_notional, notional)

    def _round_bid_ask(self, bid: float, ask: float) -> tuple[float, float]:
        decimals = self.strategy.price_decimals
        tick = 10.0 ** -decimals
        bid = round(bid, decimals)
        ask = round(ask, decimals)
        if ask <= bid:
            ask = round(bid + tick, decimals)
        return bid, ask
