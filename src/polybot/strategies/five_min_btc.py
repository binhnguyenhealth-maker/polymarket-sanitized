from __future__ import annotations

from collections.abc import Sequence
from math import erf, exp, sqrt
from statistics import median

from polybot.config import Settings
from polybot.domain import Action, MarketSnapshot, StrategyDecision
from polybot.strategies.base import Strategy
from polybot.utils import clamp as _clamp
from polybot.window_analytics.lifecycle import FiveMinWindowLifecycle, LifecycleState

_FEATURE_KEYS = (
    "order_flow_imbalance",
    "microprice_deviation",
    "micro_momentum",
    "funding_zscore",
    "oi_zscore",
    "liq_cascade",
    "basis_scaled",
    "realized_vol_scaled",
    "polymarket_mid_dislocation",
)

_FEATURE_WEIGHTS = (
    1.15,
    0.75,
    0.65,
    -0.15,
    0.20,
    0.25,
    -0.35,
    -0.40,
    -0.55,
)


def _sigmoid(value: float) -> float:
    clipped = _clamp(value, -40.0, 40.0)
    return 1.0 / (1.0 + exp(-clipped))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class FiveMinBtcStrategy(Strategy):
    name = "btc5m"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lifecycle = FiveMinWindowLifecycle(settings)

    def evaluate(self, market: MarketSnapshot, context: object) -> StrategyDecision:
        if not isinstance(context, Sequence):
            raise TypeError("FiveMinBtcStrategy expects recent MarketSnapshot history")
        history = [item for item in context if isinstance(item, MarketSnapshot)]
        lifecycle = self.lifecycle.evaluate(market)
        if lifecycle.window_start is None or lifecycle.window_end is None:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                0.0,
                "Window bounds unavailable for btc5m strategy",
                metadata={"lifecycle_state": lifecycle.state.value},
            )

        fair_value, components = self.compute_fair_value(market, history, lifecycle_seconds_to_end=lifecycle.seconds_to_end)
        half_spread = self.compute_half_spread(
            market,
            realized_vol_5s=components["realized_vol_5s"],
            basis_bps=components["basis_bps"],
        )
        edge = self.compute_edge(
            market,
            fair_value=fair_value,
            half_spread=half_spread,
            components=components,
        )
        quote_prices = self.compute_quote_prices(fair_value=fair_value, half_spread=half_spread)
        metadata: dict[str, str | int | float | bool] = {
            "lifecycle_state": lifecycle.state.value,
            "fair_value": round(fair_value, 6),
            "analytical_fv": round(components["analytical_fv"], 6),
            "residual_component": round(components["residual_component"], 6),
            "half_spread": round(half_spread, 6),
            "expected_edge": round(edge, 6),
            "up_bid": round(quote_prices["up_bid"], 6),
            "up_ask": round(quote_prices["up_ask"], 6),
            "down_bid": round(quote_prices["down_bid"], 6),
            "down_ask": round(quote_prices["down_ask"], 6),
            "flatten_aggression_ticks": lifecycle.flatten_aggression_ticks,
            "cross_spread": lifecycle.cross_spread,
        }

        if abs(components["basis_bps"]) > self.settings.btc_5min_reference_divergence_bps:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                0.0,
                "Reference divergence exceeds btc5m threshold",
                metadata=metadata | {"basis_bps": round(components["basis_bps"], 4)},
            )

        exposure_shares = abs(_to_float(market.raw.get("btc_net_exposure_shares")))
        exposure_usd = _to_float(
            market.raw.get("btc_net_exposure_usd"),
            exposure_shares * max(market.yes_price, market.no_price),
        )

        if lifecycle.state in {LifecycleState.FLATTENING, LifecycleState.PULLING}:
            emergency_flatten = self.lifecycle.needs_emergency_flatten(
                has_inventory=exposure_shares > 0.0,
                cancel_rejected=bool(market.raw.get("btc_cancel_rejected", False)),
                in_flight_fill_detected=bool(market.raw.get("btc_in_flight_fill_detected", False)),
            )
            if exposure_shares > 0.0 or emergency_flatten:
                rationale = "Flattening exposure before resolution"
                if lifecycle.state == LifecycleState.PULLING and emergency_flatten:
                    rationale = "Emergency flatten after pull race detected"
                return StrategyDecision(
                    self.name,
                    Action.CLOSE,
                    round(max(exposure_usd, self.settings.btc_5min_min_size_usd), 2),
                    1.0,
                    round(max(edge, 0.0), 6),
                    rationale,
                    metadata=metadata | {
                        "emergency_flatten": emergency_flatten,
                        "net_exposure_shares": round(exposure_shares, 6),
                    },
                )
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                0.0,
                "No open exposure to flatten",
                metadata=metadata,
            )

        if lifecycle.state == LifecycleState.QUOTING:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                round(max(edge, 0.0), 6),
                "Queue-building phase uses symmetric maker quotes",
                metadata=metadata | {"quote_mode": "symmetric"},
            )

        if lifecycle.state in {LifecycleState.WAITING, LifecycleState.SETTLING, LifecycleState.COMPOUNDING}:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                0.0,
                lifecycle.reason,
                metadata=metadata,
            )

        if edge <= self.settings.btc_5min_min_edge_to_quote:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                round(edge, 6),
                "Expected edge below btc5m quote threshold",
                metadata=metadata,
            )

        skew_signal = fair_value - market.yes_price
        if skew_signal > half_spread:
            action = Action.BUY_YES
        elif skew_signal < -half_spread:
            action = Action.BUY_NO
        else:
            return StrategyDecision(
                self.name,
                Action.HOLD,
                0.0,
                0.0,
                round(edge, 6),
                "Fair value remains within the current spread",
                metadata=metadata,
            )

        confidence = min(abs(skew_signal) / max(half_spread, 1e-9), 1.0)
        size_usd = self.compute_size_usd(edge=edge, half_spread=half_spread, confidence=confidence)
        rationale = (
            f"btc5m {lifecycle.state.value.lower()} signal: fair value {fair_value:.3f} vs "
            f"market {market.yes_price:.3f}, half-spread {half_spread:.3f}"
        )
        return StrategyDecision(
            self.name,
            action,
            round(size_usd, 2),
            round(confidence, 4),
            round(edge, 6),
            rationale,
            metadata=metadata | {"skew_signal": round(skew_signal, 6)},
        )

    def compute_fair_value(
        self,
        market: MarketSnapshot,
        history: list[MarketSnapshot],
        *,
        lifecycle_seconds_to_end: float,
    ) -> tuple[float, dict[str, float]]:
        reference_price = self._reference_price(market)
        open_price = _to_float(
            market.raw.get("btc_window_open_price", market.raw.get("window_open_price")),
            reference_price,
        )
        realized_vol_5s = self._realized_vol_5s(market, history)
        sigma_session_baseline = self._session_baseline_sigma(market, history, realized_vol_5s)
        sigma = max(realized_vol_5s, sigma_session_baseline, 1e-6)
        seconds_remaining = max(lifecycle_seconds_to_end, 1.0)
        horizon_scale = sqrt(max(seconds_remaining / 5.0, 1e-6))
        price_std = max(open_price * sigma * horizon_scale, 1e-9)
        analytical_fv = _normal_cdf((reference_price - open_price) / price_std)

        basis_bps = self._basis_bps(market)
        features = {
            "order_flow_imbalance": _clamp(
                _to_float(market.raw.get("btc_order_flow_imbalance"), market.order_book_imbalance),
                -1.0,
                1.0,
            ),
            "microprice_deviation": _clamp(
                _to_float(market.raw.get("btc_microprice_deviation"), (market.microprice or market.yes_price) - market.yes_price)
                / max(market.spread, 0.01),
                -1.0,
                1.0,
            ),
            "micro_momentum": _clamp(_to_float(market.raw.get("btc_micro_momentum"), self._micro_momentum(history)), -1.0, 1.0),
            "funding_zscore": _clamp(_to_float(market.raw.get("btc_funding_zscore")), -3.0, 3.0),
            "oi_zscore": _clamp(_to_float(market.raw.get("btc_oi_zscore")), -3.0, 3.0),
            "liq_cascade": _clamp(_to_float(market.raw.get("btc_liq_cascade")), -2.0, 2.0),
            "basis_scaled": _clamp(basis_bps / 50.0, -3.0, 3.0),
            "realized_vol_scaled": _clamp(realized_vol_5s / max(sigma_session_baseline, 1e-6), 0.0, 3.0),
            "polymarket_mid_dislocation": _clamp(
                _to_float(market.raw.get("btc_polymarket_mid_dislocation"), market.yes_price - analytical_fv),
                -1.0,
                1.0,
            ),
        }
        score = sum(weight * features[key] for key, weight in zip(_FEATURE_KEYS, _FEATURE_WEIGHTS))
        residual_component = (_sigmoid(score) - 0.5) * 0.35
        fair_value = _clamp(analytical_fv + residual_component, 0.01, 0.99)
        return fair_value, {
            "analytical_fv": analytical_fv,
            "residual_component": residual_component,
            "realized_vol_5s": realized_vol_5s,
            "sigma_session_baseline": sigma_session_baseline,
            "basis_bps": basis_bps,
        }

    def compute_half_spread(
        self,
        market: MarketSnapshot,
        *,
        realized_vol_5s: float,
        basis_bps: float,
    ) -> float:
        tick_size = max(_to_float(market.raw.get("tick_size"), 0.01), 0.0001)
        vol_multiplier = 1.0
        if self.settings.btc_5min_vol_spread_multiplier_enabled:
            vol_multiplier += min(realized_vol_5s / 0.002, 2.0) * 0.4
        basis_multiplier = 1.0
        if self.settings.btc_5min_basis_spread_multiplier_enabled:
            basis_multiplier += min(abs(basis_bps) / 25.0, 2.0) * 0.3
        total_spread_ticks = max(
            self.settings.btc_5min_min_spread_ticks,
            self.settings.btc_5min_base_spread_ticks * vol_multiplier * basis_multiplier,
        )
        return (total_spread_ticks * tick_size) / 2.0

    def compute_edge(
        self,
        market: MarketSnapshot,
        *,
        fair_value: float,
        half_spread: float,
        components: dict[str, float],
    ) -> float:
        adverse_selection_cost = _to_float(
            market.raw.get("btc_estimated_adverse_selection_cost"),
            abs(fair_value - market.yes_price) * 0.35 + abs(components["basis_bps"]) / 10_000.0 + components["realized_vol_5s"] * 4.0,
        )
        return half_spread - adverse_selection_cost

    def compute_quote_prices(self, *, fair_value: float, half_spread: float) -> dict[str, float]:
        up_bid = _clamp(fair_value - half_spread, 0.01, 0.99)
        up_ask = _clamp(fair_value + half_spread, 0.01, 0.99)
        down_fair = 1.0 - fair_value
        down_bid = _clamp(down_fair - half_spread, 0.01, 0.99)
        down_ask = _clamp(down_fair + half_spread, 0.01, 0.99)
        return {
            "up_bid": up_bid,
            "up_ask": up_ask,
            "down_bid": down_bid,
            "down_ask": down_ask,
        }

    def compute_size_usd(self, *, edge: float, half_spread: float, confidence: float) -> float:
        fraction = _clamp(
            self.settings.btc_5min_bankroll_fraction,
            self.settings.btc_5min_bankroll_fraction_min,
            self.settings.btc_5min_bankroll_fraction_max,
        )
        bankroll = self.settings.bankroll_usd if self.settings.bankroll_usd > 0 else max(self.settings.max_trade_size, 100.0)
        base_size = max(
            self.settings.btc_5min_min_size_usd,
            min(bankroll * fraction, self.settings.btc_5min_max_size_usd),
        )
        quality = _clamp(edge / max(half_spread, 1e-9), 0.0, 1.0)
        return base_size * max(quality, confidence)

    def _reference_price(self, market: MarketSnapshot) -> float:
        return _to_float(market.raw.get("btc_reference_price"), _to_float(market.reference_price, market.yes_price))

    def _basis_bps(self, market: MarketSnapshot) -> float:
        raw_basis = market.raw.get("btc_chainlink_binance_basis_bps")
        if raw_basis is not None:
            return _to_float(raw_basis)
        chainlink = _to_float(market.raw.get("btc_chainlink_price"), 0.0)
        reference = self._reference_price(market)
        if chainlink > 0.0 and reference > 0.0:
            return ((chainlink - reference) / reference) * 10_000.0
        return 0.0

    def _realized_vol_5s(self, market: MarketSnapshot, history: list[MarketSnapshot]) -> float:
        explicit = _to_float(market.raw.get("btc_realized_vol_5s"), -1.0)
        if explicit >= 0.0:
            return explicit
        prices = [self._reference_price(snapshot) for snapshot in history[-10:] if self._reference_price(snapshot) > 0.0]
        prices.append(self._reference_price(market))
        if len(prices) < 3:
            return 0.001
        returns = []
        for previous, current in zip(prices, prices[1:]):
            if previous > 0:
                returns.append((current - previous) / previous)
        if not returns:
            return 0.001
        mean = sum(returns) / len(returns)
        variance = sum((item - mean) ** 2 for item in returns) / len(returns)
        return max(sqrt(variance), 1e-6)

    def _session_baseline_sigma(self, market: MarketSnapshot, history: list[MarketSnapshot], fallback: float) -> float:
        explicit = _to_float(market.raw.get("btc_sigma_session_baseline"), -1.0)
        if explicit >= 0.0:
            return explicit
        candidates = [_to_float(snapshot.raw.get("btc_realized_vol_5s"), 0.0) for snapshot in history if _to_float(snapshot.raw.get("btc_realized_vol_5s"), 0.0) > 0.0]
        if candidates:
            return max(median(candidates), 1e-6)
        return max(fallback, 1e-6)

    def _micro_momentum(self, history: list[MarketSnapshot]) -> float:
        if len(history) < 3:
            return 0.0
        prices = [snapshot.yes_price for snapshot in history[-3:]]
        move = prices[-1] - prices[0]
        return _clamp(move / 0.05, -1.0, 1.0)


__all__ = ["FiveMinBtcStrategy"]
