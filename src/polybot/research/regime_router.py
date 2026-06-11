"""Regime Router — dual-confirmation market regime classifier.

Detects market conditions (trending, mean-reverting, choppy) and adjusts
signal gating + sizing. Uses two independent signals for dual confirmation:

1. Hurst proxy: realized_vol / ewma_vol ratio
   > 1.2 = vol expanding (trending)
   < 0.8 = vol contracting (mean-reverting)
   0.8-1.2 = neutral (choppy)

2. Autocorrelation proxy: efficiency ratio from price path
   > 0.3 = trending (price moves efficiently in one direction)
   < -0.3 = mean-reverting (price oscillates)
   -0.3 to 0.3 = choppy (random)

Dual confirmation (Ketmani pattern):
- Both agree TRENDING    -> TREND, sizing 1.0x
- Both agree MR          -> MEAN_REVERSION, sizing 0.8x
- Both agree CHOPPY      -> DEAD_ZONE, sizing 0.5x, raise threshold
- DISAGREE               -> UNKNOWN, sizing 0.5x (conservative)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RegimeType(str, Enum):
    TREND = "TREND"
    MEAN_REVERSION = "MEAN_REVERSION"
    DEAD_ZONE = "DEAD_ZONE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RegimeState:
    regime: RegimeType
    hurst_value: float | None = None
    autocorr_value: float | None = None
    gex_value: float | None = None
    sizing_multiplier: float = 1.0
    min_score_override: float | None = None
    dual_confidence: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "regime": self.regime.value,
            "hurst_value": self.hurst_value,
            "autocorr_value": self.autocorr_value,
            "gex_value": self.gex_value,
            "sizing_multiplier": self.sizing_multiplier,
            "min_score_override": self.min_score_override,
            "dual_confidence": self.dual_confidence,
        }


class RegimeRouter:
    """Dual-confirmation regime detector.

    Uses two independent signals to classify the market and adjust sizing.
    See module docstring for full details.
    """

    # Thresholds (calibrate from live data)
    HURST_TREND_THRESHOLD: float = 1.2
    HURST_MR_THRESHOLD: float = 0.8
    AUTOCORR_TREND_THRESHOLD: float = 0.3
    AUTOCORR_MR_THRESHOLD: float = -0.3

    # Sizing multipliers per regime
    TREND_SIZING: float = 1.0
    MR_SIZING: float = 0.8
    DEAD_ZONE_SIZING: float = 0.5
    UNKNOWN_SIZING: float = 0.5

    # In DEAD_ZONE, raise the minimum weighted score to be more selective
    DEAD_ZONE_MIN_SCORE: float = 0.65

    def classify(self, snap) -> RegimeState:
        """Classify the current market regime from a DecisionSnapshot.

        Uses:
        - snap.realized_vol_to_entry / snap.ewma_vol_to_entry -> hurst proxy
        - Efficiency ratio from price path -> autocorrelation proxy
        """
        # Compute hurst proxy
        hurst_value = None
        if (
            snap.realized_vol_to_entry
            and snap.ewma_vol_to_entry
            and snap.ewma_vol_to_entry > 0
        ):
            hurst_value = snap.realized_vol_to_entry / snap.ewma_vol_to_entry

        # Compute autocorrelation proxy (efficiency ratio)
        autocorr_value = None
        if (
            snap.px_at_entry
            and snap.px_open
            and snap.px_open > 0
            and snap.px_high_to_entry
            and snap.px_low_to_entry
        ):
            price_range = snap.px_high_to_entry - snap.px_low_to_entry
            if price_range > 0:
                net_move = abs(snap.px_at_entry - snap.px_open)
                raw_efficiency = net_move / price_range  # 0-1
                # Transform to -1..1 range: high efficiency = trending
                autocorr_value = raw_efficiency * 2 - 1  # 0->-1, 0.5->0, 1->+1

        # Classify each signal independently
        hurst_class = self._classify_hurst(hurst_value)
        autocorr_class = self._classify_autocorr(autocorr_value)

        # Dual confirmation
        return self._dual_confirm(
            hurst_class, autocorr_class, hurst_value, autocorr_value
        )

    def _classify_hurst(self, value: float | None) -> str:
        if value is None:
            return "unknown"
        if value > self.HURST_TREND_THRESHOLD:
            return "trending"
        if value < self.HURST_MR_THRESHOLD:
            return "mean_reverting"
        return "choppy"

    def _classify_autocorr(self, value: float | None) -> str:
        if value is None:
            return "unknown"
        if value > self.AUTOCORR_TREND_THRESHOLD:
            return "trending"
        if value < self.AUTOCORR_MR_THRESHOLD:
            return "mean_reverting"
        return "choppy"

    # GEX thresholds (notional $)
    GEX_NEGATIVE_THRESHOLD: float = -200_000_000   # dealers amplify moves
    GEX_POSITIVE_THRESHOLD: float = 200_000_000    # dealers suppress moves

    def _classify_gex(self, gex: float | None) -> str:
        """Classify GEX into a regime bucket.

        Negative GEX = dealers must buy dips / sell rallies (amplify moves).
        Positive GEX = dealers sell into rallies / buy dips (suppress moves).
        """
        if gex is None:
            return "unknown"
        if gex < self.GEX_NEGATIVE_THRESHOLD:
            return "trending"
        if gex > self.GEX_POSITIVE_THRESHOLD:
            return "mean_reverting"
        return "choppy"

    def _dual_confirm(
        self,
        hurst_class: str,
        autocorr_class: str,
        hurst_value: float | None,
        autocorr_value: float | None,
    ) -> RegimeState:
        # Both unknown
        if hurst_class == "unknown" and autocorr_class == "unknown":
            return RegimeState(
                regime=RegimeType.UNKNOWN, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=self.UNKNOWN_SIZING, dual_confidence="no_data",
            )

        # Both agree TRENDING
        if hurst_class == "trending" and autocorr_class == "trending":
            return RegimeState(
                regime=RegimeType.TREND, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=self.TREND_SIZING, dual_confidence="strong_agree",
            )

        # Both agree MEAN_REVERTING
        if hurst_class == "mean_reverting" and autocorr_class == "mean_reverting":
            return RegimeState(
                regime=RegimeType.MEAN_REVERSION, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=self.MR_SIZING, dual_confidence="strong_agree",
            )

        # Both agree CHOPPY
        if hurst_class == "choppy" and autocorr_class == "choppy":
            return RegimeState(
                regime=RegimeType.DEAD_ZONE, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=self.DEAD_ZONE_SIZING,
                min_score_override=self.DEAD_ZONE_MIN_SCORE,
                dual_confidence="strong_agree",
            )

        # One unknown, one has opinion -> weak agree with the opinionated one
        if hurst_class == "unknown":
            return self._single_signal_fallback(
                autocorr_class, hurst_value, autocorr_value
            )
        if autocorr_class == "unknown":
            return self._single_signal_fallback(
                hurst_class, hurst_value, autocorr_value
            )

        # DISAGREE -> conservative fallback (Ketmani pattern)
        return RegimeState(
            regime=RegimeType.UNKNOWN, hurst_value=hurst_value,
            autocorr_value=autocorr_value,
            sizing_multiplier=self.UNKNOWN_SIZING, dual_confidence="disagree",
        )

    def _single_signal_fallback(
        self,
        signal_class: str,
        hurst_value: float | None,
        autocorr_value: float | None,
    ) -> RegimeState:
        """When only one signal has data, use it with dampened confidence."""
        if signal_class == "trending":
            return RegimeState(
                regime=RegimeType.TREND, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=0.8, dual_confidence="weak_agree",
            )
        if signal_class == "mean_reverting":
            return RegimeState(
                regime=RegimeType.MEAN_REVERSION, hurst_value=hurst_value,
                autocorr_value=autocorr_value,
                sizing_multiplier=0.6, dual_confidence="weak_agree",
            )
        # choppy single signal
        return RegimeState(
            regime=RegimeType.DEAD_ZONE, hurst_value=hurst_value,
            autocorr_value=autocorr_value,
            sizing_multiplier=self.DEAD_ZONE_SIZING,
            min_score_override=self.DEAD_ZONE_MIN_SCORE,
            dual_confidence="weak_agree",
        )
