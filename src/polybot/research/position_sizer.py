"""Kelly-criterion position sizer for binary options.

Computes optimal position sizes using the Kelly criterion adapted for
Polymarket binary options, with per-asset, per-hour, and regime-based
multipliers derived from the comprehensive alpha audit.

Kelly for binary options:
    f* = (b * p - q) / b
where:
    p = model's estimated win probability
    q = 1 - p
    b = (1 - market_price) / market_price  (net odds)

At market_price = 0.50, b = 1.0, so f* = 2p - 1.

Uses quarter Kelly by default for safety.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SizeResult:
    """Output of position sizing calculation."""

    size_usd: float  # Final position size in USD
    size_shares: float  # Shares at the given price
    kelly_fraction: float  # Raw Kelly fraction before caps
    regime_mult: float  # Regime sizing multiplier applied
    asset_mult: float  # Per-asset multiplier applied
    hour_mult: float  # Per-hour multiplier applied
    method: str  # "kelly" or "fallback_fixed"

    def to_dict(self) -> dict:
        return {
            "size_usd": round(self.size_usd, 2),
            "size_shares": round(self.size_shares, 2),
            "kelly_fraction": round(self.kelly_fraction, 4),
            "regime_mult": round(self.regime_mult, 2),
            "asset_mult": round(self.asset_mult, 2),
            "hour_mult": round(self.hour_mult, 2),
            "method": self.method,
        }


# Per-asset multipliers from comprehensive audit (stat-sig findings)
ASSET_MULTIPLIERS: dict[str, float] = {
    "doge": 1.10,  # +$1.62/trade, 95% CI [+0.37, +2.76]
    "sol": 1.10,  # +$1.48/trade, 95% CI [+0.65, +2.34]
    "bnb": 0.70,  # -$0.61/trade, worst performer
    "eth": 0.90,  # $0.00/trade, zero edge
    "btc": 1.00,  # neutral
    "xrp": 1.00,  # neutral
}

# Per-hour multipliers from comprehensive audit (stat-sig findings)
HOUR_MULTIPLIERS: dict[int, float] = {
    20: 0.50,  # -$0.50/trade, 126 trades, biggest drag
    21: 1.20,  # +$1.07/trade, CI entirely > 0
    22: 1.30,  # +$1.33/trade, CI entirely > 0
    # All other hours: 1.0 (default)
}


class PositionSizer:
    """Binary options Kelly criterion position sizer.

    Kelly for binary options:
        f* = (b * p - q) / b
    where:
        p = model's estimated win probability
        q = 1 - p
        b = (1 - market_price) / market_price  (net odds)

    At market_price = 0.50, b = 1.0, so f* = 2p - 1.

    Uses quarter Kelly by default for safety.
    """

    def __init__(
        self,
        bankroll: float = 1000.0,
        kelly_fraction_cap: float = 0.25,  # Quarter Kelly
        min_size_usd: float = 2.50,
        max_size_usd: float = 50.00,
        max_kelly_raw: float = 0.15,  # Never risk >15% of bankroll per trade
    ) -> None:
        self.bankroll = bankroll
        self.kelly_fraction_cap = kelly_fraction_cap
        self.min_size_usd = min_size_usd
        self.max_size_usd = max_size_usd
        self.max_kelly_raw = max_kelly_raw

    def compute_size(
        self,
        estimated_accuracy: float | None,
        market_price: float,
        regime_sizing_mult: float = 1.0,
        asset: str = "btc",
        utc_hour: int | None = None,
        confidence: float = 1.0,
    ) -> SizeResult:
        """Compute position size using Kelly criterion with multipliers.

        Args:
            estimated_accuracy: Model's estimated win probability (0-1).
                If None, falls back to fixed sizing.
            market_price: Entry price on Polymarket (0.01-0.99)
            regime_sizing_mult: From RegimeRouter (0.5-1.0)
            asset: Asset name for per-asset multiplier
            utc_hour: UTC hour (0-23) for per-hour multiplier.
                None = no hour adjustment.
            confidence: Signal confidence (0-1) as additional scaling factor
        """
        asset_mult = ASSET_MULTIPLIERS.get(asset.lower(), 1.0)
        hour_mult = (
            HOUR_MULTIPLIERS.get(utc_hour, 1.0) if utc_hour is not None else 1.0
        )

        # Fallback: if no accuracy estimate, use fixed $5 with multipliers
        # Cap accuracy at 99% instead of rejecting 1.0 entirely
        if estimated_accuracy is not None and estimated_accuracy >= 1.0:
            estimated_accuracy = 0.99
        if (
            estimated_accuracy is None
            or estimated_accuracy <= 0
        ):
            base_size = 5.0 * regime_sizing_mult * asset_mult * hour_mult * confidence
            size_usd = max(self.min_size_usd, min(base_size, self.max_size_usd))
            shares = round(size_usd / market_price, 2) if market_price > 0 else 0.0
            return SizeResult(
                size_usd=round(size_usd, 2),
                size_shares=shares,
                kelly_fraction=0.0,
                regime_mult=regime_sizing_mult,
                asset_mult=asset_mult,
                hour_mult=hour_mult,
                method="fallback_fixed",
            )

        # Kelly calculation for binary options
        p = estimated_accuracy
        q = 1.0 - p
        market_price = max(0.01, min(market_price, 0.99))
        b = (1.0 - market_price) / market_price  # Net odds

        kelly_raw = (b * p - q) / b

        # Cap Kelly fraction
        kelly_capped = max(
            0.0, min(kelly_raw * self.kelly_fraction_cap, self.max_kelly_raw)
        )

        # Apply all multipliers
        size_usd = (
            self.bankroll
            * kelly_capped
            * regime_sizing_mult
            * asset_mult
            * hour_mult
            * min(confidence, 1.0)  # Scale by signal confidence
        )

        # No edge: return zero size instead of clamping up to min_size
        if kelly_capped <= 0:
            return SizeResult(
                size_usd=0.0,
                size_shares=0.0,
                kelly_fraction=round(kelly_capped, 4),
                regime_mult=regime_sizing_mult,
                asset_mult=asset_mult,
                hour_mult=hour_mult,
                method="no_edge",
            )

        # Clamp to bounds
        size_usd = max(self.min_size_usd, min(size_usd, self.max_size_usd))
        shares = round(size_usd / market_price, 2) if market_price > 0 else 0.0

        return SizeResult(
            size_usd=round(size_usd, 2),
            size_shares=shares,
            kelly_fraction=round(kelly_capped, 4),
            regime_mult=regime_sizing_mult,
            asset_mult=asset_mult,
            hour_mult=hour_mult,
            method="kelly",
        )
