"""Batch-1 challenger lane strategies.

⚠️ RESEARCH VERDICT (2026-04-17, Task E1): NO-TAKER-EDGE.

The 11 `fill_mode="taker"` signal-entry call-sites in this module were
rigorously tested under CPCV + Deflated Sharpe + block-bootstrap on
n=88,128 clean OOS observations from binance_windows.parquet. Result:
1 of 4 promotion criteria passed. Cost-adjusted IC CI spans zero;
Deflated Sharpe collapses to ~0 under honest n_trials=1280 deflator.

This matches published literature (Liu 2026, Akey et al. 2026): Polymarket
short-dated crypto taker flow is structurally adversely selected above
the cost-recovery threshold.

POLICY (per CLAUDE.md "Research-Before-Strategy"):
  - These lanes remain in the codebase for data collection and possible
    future RE-evaluation with a materially different feature set.
  - Parameter tuning of any kind on these lanes is PROHIBITED until
    a new pre-registration file has been committed to `results/`
    and the hypothesis has been validated on a fresh OOS holdout.
  - Flipping any `fill_mode="taker"` to `fill_mode="maker"` is a
    different strategy and requires its own pre-registration
    (OCA maker variants were tested and retired by Task E2).

See `results/2026-04-17-task-E1-output.md` for the full scoreboard and
`coordination/archive/2026-04-17-task-E1-taker-edge.md` for the task
spec. OCA entry is already killed (`early_limit_ab_pct = 0.0`,
`early_limit_enabled = False`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from polybot.research.strategy_config import DecisionSnapshot, Signal, StrategyConfig
from polybot.research.weight_manager import VoterWeightManager, adaptive_weights_enabled

if TYPE_CHECKING:
    from polybot.research.regime_router import RegimeRouter


SCORING_DIRECTION_NEUTRAL_VOTERS = frozenset({
    "autocorr",
    "hurst",
    "entropy",
    "poly_activity",
    "vpin",
    "spread_velocity",
    "deribit_dvol",
    "liq_proximity",
    "mempool",
})


def _deribit_metrics_fresh(
    snap: DecisionSnapshot,
    *,
    max_age_minutes: float = 15.0,
) -> bool:
    """Return True when the Deribit-derived fields are recent enough to trust."""
    last_update_ts = getattr(snap, "deribit_last_update_ts", None)
    if last_update_ts is None:
        return True
    age_minutes = (time.time() - last_update_ts) / 60.0
    return age_minutes <= max_age_minutes


@dataclass
class _SingleLaneStrategy(StrategyConfig):
    lane_model_name: str = "momentum"

    def generate_all_signals(
        self,
        snap: DecisionSnapshot,
        bias_tracker=None,
    ) -> dict[str, Signal]:
        return {self.lane_model_name: self.generate_signal(snap, bias_tracker=bias_tracker)}


@dataclass
class MomentumSol5mConfig(_SingleLaneStrategy):
    """Control momentum narrowed to the only consistently positive slice."""

    lane_model_name: str = "momentum_sol_5m"
    asset_allowlist: tuple[str, ...] = ("sol",)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class VolRegimeMomentumConfig(_SingleLaneStrategy):
    lane_model_name: str = "vol_regime_momentum"
    momentum_dead_zone_bps: float = 5.0
    vol_expansion_threshold: float = 0.0002  # was 0.0015 (9x median, 0% pass rate)
    vol_vs_ewma_ratio_floor: float = 0.9
    vol_regime_move_bps: float = 5.0

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.realized_vol_to_entry < self.vol_expansion_threshold:
            return Signal("PASS", 0.0, 0.0)
        if (
            snap.ewma_vol_to_entry is not None
            and snap.ewma_vol_to_entry > 0.0
            and snap.realized_vol_to_entry / snap.ewma_vol_to_entry < self.vol_vs_ewma_ratio_floor
        ):
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < max(self.momentum_dead_zone_bps, self.vol_regime_move_bps):
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        edge = self._momentum_edge(abs(move_bps))
        confidence = min(abs(move_bps) / 20.0, 1.0)
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        return Signal(direction, edge, confidence, estimated_accuracy=accuracy, fill_mode="taker")


@dataclass
class VolSupertrendChallengerConfig(_SingleLaneStrategy):
    lane_model_name: str = "vol_supertrend_challenger"
    momentum_dead_zone_bps: float = 3.0
    z_threshold: float = 1.0
    edge_per_z: float = 0.03
    max_edge: float = 0.10
    edge_range_position_threshold: float = 0.8
    min_range_bps_to_entry: float = 5.0

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.realized_vol_to_entry <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.range_position_at_entry is None or snap.px_range_bps_to_entry is None:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_range_bps_to_entry < self.min_range_bps_to_entry:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        z_move = abs(move_bps) / max(snap.realized_vol_to_entry * 10000.0, 1e-6)
        if z_move < self.z_threshold:
            return Signal("PASS", 0.0, 0.0)

        if move_bps > 0 and snap.range_position_at_entry < self.edge_range_position_threshold:
            return Signal("PASS", 0.0, 0.0)
        if move_bps < 0 and snap.range_position_at_entry > 1.0 - self.edge_range_position_threshold:
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        edge = min(z_move * self.edge_per_z, self.max_edge)
        confidence = min(z_move / 3.0, 1.0)
        signal = Signal(direction, round(edge, 4), round(confidence, 4), estimated_accuracy=self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction), fill_mode="taker")
        return self._maybe_flip_to_cheap_side(signal, snap)


@dataclass
class DivergenceChallengerConfig(_SingleLaneStrategy):
    lane_model_name: str = "divergence_challenger"
    momentum_dead_zone_bps: float = 2.0  # tuned: walk-forward PASS with 93+13 trades
    div_min_move_bps: float = 5.0
    rsi_slope_min: float = 1.0  # tuned from 3.0: more signals, still profitable OOS
    rsi_overbought: float = 55.0
    rsi_oversold: float = 35.0
    div_edge: float = 0.05

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.rsi_at_entry is None or snap.rsi_at_midpoint is None:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < self.div_min_move_bps:
            return Signal("PASS", 0.0, 0.0)

        rsi_slope = snap.rsi_at_entry - snap.rsi_at_midpoint
        if abs(rsi_slope) < self.rsi_slope_min:
            return Signal("PASS", 0.0, 0.0)

        bearish_divergence = move_bps > 0 and rsi_slope < 0
        bullish_divergence = move_bps < 0 and rsi_slope > 0
        # Conservative accuracy — divergence is contrarian, not calibrated yet
        est_acc = 0.55
        if bearish_divergence:
            if snap.rsi_at_entry < self.rsi_overbought:
                return Signal("PASS", 0.0, 0.0)
            return Signal("BUY_NO", self.div_edge, min(abs(rsi_slope) / 10.0, 1.0), fill_mode="taker", estimated_accuracy=est_acc)
        if bullish_divergence:
            if snap.rsi_at_entry > self.rsi_oversold:
                return Signal("PASS", 0.0, 0.0)
            return Signal("BUY_YES", self.div_edge, min(abs(rsi_slope) / 10.0, 1.0), fill_mode="taker", estimated_accuracy=est_acc)
        return Signal("PASS", 0.0, 0.0)


@dataclass
class BasisCompositeConfig(_SingleLaneStrategy):
    """Composite signal: feature gates + Binance-Polymarket basis + orderflow."""

    lane_model_name: str = "basis_composite"
    momentum_dead_zone_bps: float = 5.0
    max_market_spread_c: float = 10.0  # basis lane has its own fine-grained spread gates below

    # Feature gate thresholds
    gate_max_kurtosis: float = 5.0
    gate_min_spread_c: float = 2.0
    gate_max_spread_c: float = 10.0
    gate_sol_min_edge: float = 0.20  # filters 3-5bps bucket (edge=0.17), allows 5+bps (edge=0.23)

    # Composite weights
    w_basis: float = 0.5
    w_flow: float = 0.3

    # Composite threshold
    min_composite: float = 0.6

    # Basis rejection threshold — if basis < this, skip (Poly already repriced)
    basis_rejection: float = -0.02

    # Edge bounds
    max_edge: float = 0.12

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Layer 0: inherited max spread gate
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)

        # Layer 1: Feature gates
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)

        if (
            snap.excess_kurtosis_to_entry is not None
            and snap.excess_kurtosis_to_entry > self.gate_max_kurtosis
        ):
            return Signal("PASS", 0.0, 0.0)

        if snap.poly_spread_cents is not None:
            if snap.poly_spread_cents < self.gate_min_spread_c:
                return Signal("PASS", 0.0, 0.0)
            if snap.poly_spread_cents > self.gate_max_spread_c:
                return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0

        if abs(move_bps) < self.momentum_dead_zone_bps:
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        momentum_edge = self._momentum_edge(abs(move_bps))

        # Gate: SOL requires higher edge (50% WR baseline — worst asset)
        if snap.asset == "sol" and momentum_edge < self.gate_sol_min_edge:
            return Signal("PASS", 0.0, 0.0)

        # Layer 2a: Basis magnitude
        basis_score = 0.0
        if snap.poly_mid_at_entry is not None:
            implied_prob = 0.50 + momentum_edge * (1.0 if move_bps > 0 else -1.0)
            if direction == "BUY_YES":
                basis = implied_prob - snap.poly_mid_at_entry
            else:
                basis = snap.poly_mid_at_entry - implied_prob
            basis_score = max(min(basis / 0.05, 1.0), -1.0)
            if basis < self.basis_rejection:
                return Signal("PASS", 0.0, 0.0)

        # Layer 2b: Orderflow confirmation
        flow_score = 0.0
        if snap.taker_buy_vol is not None and snap.taker_sell_vol is not None:
            total_vol = snap.taker_buy_vol + snap.taker_sell_vol
            if total_vol > 0:
                ofi = (snap.taker_buy_vol - snap.taker_sell_vol) / total_vol
                flow_score = ofi if direction == "BUY_YES" else -ofi

        # Layer 3: Composite score
        s_momentum = min(abs(move_bps) / 15.0, 1.0)
        composite = s_momentum + self.w_basis * basis_score + self.w_flow * flow_score

        if composite < self.min_composite:
            return Signal("PASS", 0.0, 0.0)

        edge_multiplier = 1.0 + 0.3 * max(composite - self.min_composite, 0.0)
        final_edge = min(momentum_edge * max(edge_multiplier, 0.8), self.max_edge)
        confidence = min(composite / 1.5, 1.0)
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)

        signal = Signal(direction, round(final_edge, 4), round(confidence, 4), estimated_accuracy=accuracy, fill_mode="taker")
        return self._maybe_flip_to_cheap_side(signal, snap)


@dataclass
class Sniper15mConfig(_SingleLaneStrategy):
    lane_model_name: str = "sniper_15m"
    momentum_dead_zone_bps: float = 3.0
    min_signal_edge: float = 0.25  # requires 8+ bps move (edge=0.30), filters weak 3-5bps (edge=0.17)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 15:
            return Signal("PASS", 0.0, 0.0)
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS" or sig.edge < self.min_signal_edge:
            return Signal("PASS", 0.0, 0.0)
        return sig


@dataclass
class HighConfidenceConfig(_SingleLaneStrategy):
    lane_model_name: str = "high_confidence"
    momentum_dead_zone_bps: float = 3.0
    min_confidence: float = 0.66

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS" or sig.confidence < self.min_confidence:
            return Signal("PASS", 0.0, 0.0)
        return sig


@dataclass
class ConfluenceConfig(_SingleLaneStrategy):
    lane_model_name: str = "confluence"
    momentum_dead_zone_bps: float = 2.0  # tuned from 5.0: walk-forward PASS ($1.01/tr OOS)
    z_threshold: float = 0.3
    edge_range_position_threshold: float = 0.5  # tuned from 0.8: biggest single improvement
    min_range_bps_to_entry: float = 0.0  # tuned from 5.0: was rejecting profitable trades
    min_flip_ev: float = 0.20  # tuned from 0.05: marginal flips were value-destroying

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return Signal("PASS", 0.0, 0.0)

        if snap.realized_vol_to_entry <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.range_position_at_entry is None or snap.px_range_bps_to_entry is None:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_range_bps_to_entry < self.min_range_bps_to_entry:
            return Signal("PASS", 0.0, 0.0)
            
        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        z_move = abs(move_bps) / max(snap.realized_vol_to_entry * 10000.0, 1e-6)
        if z_move < self.z_threshold:
            return Signal("PASS", 0.0, 0.0)

        if move_bps > 0 and snap.range_position_at_entry < self.edge_range_position_threshold:
            return Signal("PASS", 0.0, 0.0)
        if move_bps < 0 and snap.range_position_at_entry > 1.0 - self.edge_range_position_threshold:
            return Signal("PASS", 0.0, 0.0)

        return sig


@dataclass
class ConfluenceSolBtc5mConfig(ConfluenceConfig):
    """Confluence lane restricted to the profitable BTC/SOL 5m slice."""

    lane_model_name: str = "confluence_sol_btc_5m"
    asset_allowlist: tuple[str, ...] = ("sol", "btc")

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class PolyConfirmationConfig(_SingleLaneStrategy):
    lane_model_name: str = "poly_confirmation"
    momentum_dead_zone_bps: float = 1.0  # tuned from 3.0: 3-fold WF PASS, +$0.51/tr OOS
    poly_confirmation_buffer: float = 0.01
    max_entry_price: float = 0.55  # P0: tightened from 0.80 — $0.55-0.70 zone is structurally unprofitable
    max_market_spread_c: float = 3.0  # P1: explicit spread cap (was inheriting 5.0)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # P1: spread enforcement — this lane calls _generate_momentum_signal directly
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        # P0: restrict to 5m where evidence is strongest (+$1.07/trade CI-positive)
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)

        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return Signal("PASS", 0.0, 0.0)

        poly_mid = snap.poly_mid_at_entry
        if poly_mid is None:
            return Signal("PASS", 0.0, 0.0)
            
        if sig.direction == "BUY_YES":
            fair_value = 0.50 + sig.edge
            if poly_mid >= fair_value - self.poly_confirmation_buffer:
                return Signal("PASS", 0.0, 0.0)
        else:
            fair_value = 0.50 - sig.edge
            if poly_mid <= fair_value + self.poly_confirmation_buffer:
                return Signal("PASS", 0.0, 0.0)
            
        return sig


@dataclass
class PolyConfirmationSolDoge5mConfig(PolyConfirmationConfig):
    """Poly-confirmation narrowed to the highest-earning assets on 5m."""

    lane_model_name: str = "poly_confirmation_sol_doge_5m"
    asset_allowlist: tuple[str, ...] = ("sol", "doge")

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class FlowConfirmedConfig(_SingleLaneStrategy):
    lane_model_name: str = "flow_confirmed"
    momentum_dead_zone_bps: float = 5.0
    min_ofi: float = 0.10
    max_entry_price: float = 0.55  # P1: explicit cap (was inheriting 0.80)
    max_market_spread_c: float = 12.0  # P1: flow signal works in wider spreads

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # P1: spread enforcement — this lane calls _generate_momentum_signal directly
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        # P0: restrict to 5m where evidence is strongest (5m profitable, 15m pure drag)
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)

        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return Signal("PASS", 0.0, 0.0)
            
        if snap.taker_buy_vol is None or snap.taker_sell_vol is None:
            return Signal("PASS", 0.0, 0.0)
            
        total_vol = snap.taker_buy_vol + snap.taker_sell_vol
        if total_vol <= 0:
            return Signal("PASS", 0.0, 0.0)
            
        ofi = (snap.taker_buy_vol - snap.taker_sell_vol) / total_vol
        
        if sig.direction == "BUY_YES" and ofi <= self.min_ofi:
            return Signal("PASS", 0.0, 0.0)
        if sig.direction == "BUY_NO" and ofi >= -self.min_ofi:
            return Signal("PASS", 0.0, 0.0)
            
        return sig


@dataclass
class FlowConfirmedSolConfig(FlowConfirmedConfig):
    """SOL-only specialization of the best current high-WR flow lane."""

    lane_model_name: str = "flow_confirmed_sol"
    asset_allowlist: tuple[str, ...] = ("sol",)


@dataclass
class FlowConfirmedBtcConfig(FlowConfirmedConfig):
    """BTC-only specialization of the best current high-WR flow lane."""

    lane_model_name: str = "flow_confirmed_btc"
    asset_allowlist: tuple[str, ...] = ("btc",)


@dataclass
class FlowConfirmedDogeConfig(FlowConfirmedConfig):
    """DOGE-only specialization where flow-confirmed has strongest edge."""

    lane_model_name: str = "flow_confirmed_doge"
    asset_allowlist: tuple[str, ...] = ("doge",)


@dataclass
class FlowConfirmed2123UtcConfig(FlowConfirmedConfig):
    """Flow-confirmed lane restricted to the strongest UTC hours."""

    lane_model_name: str = "flow_confirmed_21_23utc"
    premium_hours: tuple[int, ...] = (21, 22, 23)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        from datetime import datetime, timezone as tz

        hour = datetime.fromtimestamp(snap.window_start_ms / 1000, tz=tz.utc).hour
        if hour not in self.premium_hours:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class SpreadCompressionConfig(_SingleLaneStrategy):
    """Maker signal: trade momentum when Polymarket spread is compressing."""

    lane_model_name: str = "spread_compression"
    momentum_dead_zone_bps: float = 2.0  # tuned from 3.0: walk-forward PASS, +71% trades
    max_compression_rate: float = 0.95
    min_open_spread_c: float = 3.0  # tuned from 4.0: 3c spread bucket is profitable

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.spread_at_open is None or snap.spread_compression_rate is None:
            return Signal("PASS", 0.0, 0.0)
        if snap.spread_at_open < self.min_open_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.spread_compression_rate >= self.max_compression_rate:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < self.momentum_dead_zone_bps:
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        base_edge = self._momentum_edge(abs(move_bps))
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        compression_bonus = 1.0 + 0.5 * max(self.max_compression_rate - snap.spread_compression_rate, 0.0)
        edge = min(base_edge * compression_bonus, 0.12)
        confidence = min(abs(move_bps) / 15.0, 1.0)
        return Signal(
            direction,
            round(edge, 4),
            round(confidence, 4),
            fill_mode="maker",
            estimated_accuracy=accuracy,
        )


@dataclass
class AdverseSelectionRegimeConfig(_SingleLaneStrategy):
    """Maker signal: trade momentum only in low-vol/thin-tail regimes."""

    lane_model_name: str = "adverse_selection_regime"
    momentum_dead_zone_bps: float = 3.0
    max_realized_vol: float = 0.0015
    min_realized_vol: float = 0.0011  # above vol_floor (0.001) to reject thin-data windows
    max_vol_expansion_ratio: float = 1.2
    max_kurtosis: float = 4.0

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)
        if snap.realized_vol_to_entry <= self.min_realized_vol:
            return Signal("PASS", 0.0, 0.0)
        if snap.realized_vol_to_entry > self.max_realized_vol:
            return Signal("PASS", 0.0, 0.0)
        if (
            snap.ewma_vol_to_entry is not None
            and snap.ewma_vol_to_entry > 0.0
            and snap.realized_vol_to_entry / snap.ewma_vol_to_entry > self.max_vol_expansion_ratio
        ):
            return Signal("PASS", 0.0, 0.0)
        if (
            snap.excess_kurtosis_to_entry is not None
            and snap.excess_kurtosis_to_entry > self.max_kurtosis
        ):
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < self.momentum_dead_zone_bps:
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        edge = self._momentum_edge(abs(move_bps))
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        confidence = min(abs(move_bps) / 15.0, 1.0)
        signal = Signal(
            direction,
            round(edge, 4),
            round(confidence, 4),
            fill_mode="maker",
            estimated_accuracy=accuracy,
        )
        return self._maybe_flip_to_cheap_side(signal, snap)


@dataclass
class StrongMomentumConfig(_SingleLaneStrategy):
    """Momentum with min move_bps filter — backtested 78.3% on 1,981 trades.

    Backtested on 8,491 windows (2026-04-10): trades with move_bps >= 8
    hit 78.3% accuracy [76.4%, 80.1% CI] vs 72.3% baseline on all trades.
    Trades below 8 bps drag accuracy to ~65.8%.
    """

    lane_model_name: str = "strong_momentum"
    momentum_dead_zone_bps: float = 8.0
    min_move_bps: float = 8.0

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0

        if abs(move_bps) < max(self.momentum_dead_zone_bps, self.min_move_bps):
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"
        edge = self._momentum_edge(abs(move_bps))
        confidence = min(abs(move_bps) / 20.0, 1.0)
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        signal = Signal(direction, edge, confidence, estimated_accuracy=accuracy, fill_mode="taker")
        return self._maybe_flip_to_cheap_side(signal, snap)


@dataclass
class BasisSolXrpConfig(BasisCompositeConfig):
    """BasisComposite restricted to SOL+XRP — walk-forward $1.05/trade, 83.3% WR."""
    lane_model_name: str = "basis_sol_xrp"
    asset_allowlist: tuple[str, ...] = ("sol", "xrp")
    gate_max_kurtosis: float = 5.0


@dataclass
class Basis15mConfig(BasisCompositeConfig):
    """BasisComposite on 15m windows only — 15m is 75-85% WR across all strategies."""
    lane_model_name: str = "basis_15m"
    asset_allowlist: tuple[str, ...] = ("sol", "xrp", "doge", "btc")
    gate_max_kurtosis: float = 5.0

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 15:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class BasisNoBnbEthConfig(BasisCompositeConfig):
    """BasisComposite excluding BNB+ETH — walk-forward $1.14/trade, 83.3% WR."""
    lane_model_name: str = "basis_no_bnb_eth"
    asset_allowlist: tuple[str, ...] = ("sol", "xrp", "doge", "btc")
    gate_max_kurtosis: float = 5.0


@dataclass
class MeanReversionConfig(_SingleLaneStrategy):
    """Momentum exhaustion signal: bet contrarian only when vol is compressing
    and move looks overextended. Pure contrarian lost money — this version
    requires exhaustion evidence before fading.

    Filters:
    1. Large move (15+ bps) — something to fade
    2. Vol compression — realized_vol < ewma_vol (momentum slowing)
    3. High kurtosis — fat tail = overshoot likely
    4. Cheap fill price — asymmetric payout
    """
    lane_model_name: str = "mean_reversion"
    min_move_bps: float = 10.0
    max_fill_price: float = 0.50
    momentum_dead_zone_bps: float = 15.0
    max_vol_ratio: float = 0.9  # realized/ewma < 0.9 = vol compressing
    min_kurtosis: float = 2.0  # excess kurtosis > 2 = fat tails = overshoot

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < self.min_move_bps:
            return Signal("PASS", 0.0, 0.0)

        # Exhaustion filter 1: vol must be compressing (momentum fading)
        if snap.ewma_vol_to_entry is None or snap.ewma_vol_to_entry <= 0:
            return Signal("PASS", 0.0, 0.0)
        if snap.realized_vol_to_entry / snap.ewma_vol_to_entry > self.max_vol_ratio:
            return Signal("PASS", 0.0, 0.0)

        # Exhaustion filter 2: fat tails = overshoot
        if snap.excess_kurtosis_to_entry is None or snap.excess_kurtosis_to_entry < self.min_kurtosis:
            return Signal("PASS", 0.0, 0.0)

        # CONTRARIAN: bet against the move
        direction = "BUY_NO" if move_bps > 0 else "BUY_YES"

        # Only trade if the contrarian option is cheap
        if direction == "BUY_NO":
            bid = snap.poly_bid_at_entry
            if bid is None or bid <= 0:
                return Signal("PASS", 0.0, 0.0)
            fill_est = round(1.0 - bid, 4)
        else:
            ask = snap.poly_ask_at_entry
            if ask is None or ask <= 0:
                return Signal("PASS", 0.0, 0.0)
            fill_est = ask

        if fill_est > self.max_fill_price:
            return Signal("PASS", 0.0, 0.0)

        edge = 0.05
        confidence = min(abs(move_bps) / 30.0, 1.0)
        return Signal(direction, edge, confidence, estimated_accuracy=None, fill_mode="taker")


@dataclass
class TimeOfDayConfig(_SingleLaneStrategy):
    """Momentum filtered to premium UTC hours (21-22).

    Backtest showed mixed results (fails walk-forward on historical data)
    but kept live because market microstructure may have changed.
    Paper trading is the real validation.
    """
    lane_model_name: str = "time_of_day"
    premium_hours: tuple[int, ...] = (21, 22)
    max_entry_price: float = 0.65  # P1: wider than default — premium hours have higher WR
    max_market_spread_c: float = 3.0  # P1: explicit spread cap
    max_entry_price_yes: float = 0.65  # P1: YES asymmetry — premium hours justify wider cap

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # P1: 5m only — no evidence for other durations in premium hours
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        # P1: spread enforcement — this lane calls _generate_momentum_signal directly
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        from datetime import datetime, timezone as tz
        hour = datetime.fromtimestamp(snap.window_start_ms / 1000, tz=tz.utc).hour
        if hour not in self.premium_hours:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class VotingConfig(_SingleLaneStrategy):
    """Ensemble: collect signals from multiple strategies, trade only when
    enough agree on the same direction.

    This replaces running N independent lanes that pile 8 bets on the same
    window.  One trade per window, backed by consensus.

    Data (15.4hrs, 1365 windows):
        >=5 votes: 50 trades, 56% WR, $1.38/trade
        >=6 votes: 18 trades, 94% WR, $2.80/trade
    """

    lane_model_name: str = "voting"
    min_votes: int = 5

    # Build voter strategies once at init
    def __post_init__(self) -> None:
        super().__post_init__()
        # Instantiate all voter strategies — they share our base config
        # (blocklist, max_entry_price, etc.) but each has its own signal logic
        self._voters: list[tuple[str, StrategyConfig]] = [
            ("momentum_control", StrategyConfig()),
            ("vol_supertrend", VolSupertrendChallengerConfig()),
            ("strong_momentum", StrongMomentumConfig()),
            ("confluence", ConfluenceConfig()),
            ("poly_confirmation", PolyConfirmationConfig()),
            ("high_confidence", HighConfidenceConfig()),
            ("flow_confirmed", FlowConfirmedConfig()),
            ("vol_regime", VolRegimeMomentumConfig()),
            ("divergence", DivergenceChallengerConfig()),
            ("spread_compression", SpreadCompressionConfig()),
        ]

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Collect votes
        buy_yes_votes: list[Signal] = []
        buy_no_votes: list[Signal] = []

        for name, voter in self._voters:
            try:
                sig = voter.generate_signal(snap, bias_tracker=bias_tracker)
            except Exception:
                continue
            if sig.direction == "BUY_YES":
                buy_yes_votes.append(sig)
            elif sig.direction == "BUY_NO":
                buy_no_votes.append(sig)

        # Pick the direction with more votes (if it meets threshold)
        if len(buy_yes_votes) >= self.min_votes and len(buy_yes_votes) >= len(buy_no_votes):
            # Average the edge and accuracy from voters
            avg_edge = sum(s.edge for s in buy_yes_votes) / len(buy_yes_votes)
            avg_acc = None
            accs = [s.estimated_accuracy for s in buy_yes_votes if s.estimated_accuracy is not None]
            if accs:
                avg_acc = round(sum(accs) / len(accs), 4)
            confidence = min(len(buy_yes_votes) / len(self._voters), 1.0)
            return Signal("BUY_YES", round(avg_edge, 4), round(confidence, 4),
                         fill_mode="taker", estimated_accuracy=avg_acc)

        if len(buy_no_votes) >= self.min_votes and len(buy_no_votes) > len(buy_yes_votes):
            avg_edge = sum(s.edge for s in buy_no_votes) / len(buy_no_votes)
            avg_acc = None
            accs = [s.estimated_accuracy for s in buy_no_votes if s.estimated_accuracy is not None]
            if accs:
                avg_acc = round(sum(accs) / len(accs), 4)
            confidence = min(len(buy_no_votes) / len(self._voters), 1.0)
            return Signal("BUY_NO", round(avg_edge, 4), round(confidence, 4),
                         fill_mode="taker", estimated_accuracy=avg_acc)

        return Signal("PASS", 0.0, 0.0)


@dataclass
class Voting5Sol5mConfig(VotingConfig):
    """Voting >=5 lane narrowed to the profitable SOL 5m sub-slice."""

    lane_model_name: str = "voting_5_sol_5m"
    min_votes: int = 5
    asset_allowlist: tuple[str, ...] = ("sol",)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class CompositeFilterConfig(_SingleLaneStrategy):
    """Momentum with statistically validated filters.

    Three filters survived dedup analysis (n=510 independent bets):
    - spread <= 2c: CI [+$0.07, +$1.45]
    - edge >= 0.10: CI [+$0.24, +$2.49]
    - entry >= 130s: CI [+$0.22, +$2.84]

    Projected: ~242 trades/day, 59.4% WR, $1.43/trade
    """
    lane_model_name: str = "composite_filter"
    max_spread_at_create_c: float = 2.0
    min_signal_edge: float = 0.10

    def __post_init__(self) -> None:
        super().__post_init__()
        # Override 5m entry to 130s (10s later than default 120s)
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 130

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return sig
        # Edge gate
        if sig.edge < self.min_signal_edge:
            return Signal("PASS", 0.0, 0.0)
        return sig


@dataclass
class CompositeVotingConfig(VotingConfig):
    """Voting ensemble + composite filters.

    Combines voting consensus (>=5 strategies agree) with the three
    statistically validated filters. Should produce the highest quality
    trades at moderate frequency.
    """
    lane_model_name: str = "composite_voting"
    min_votes: int = 5
    max_spread_at_create_c: float = 2.0
    min_signal_edge: float = 0.10

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 130

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        sig = super().generate_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return sig
        if sig.edge < self.min_signal_edge:
            return Signal("PASS", 0.0, 0.0)
        return sig


@dataclass
class BookConfirmedConfig(_SingleLaneStrategy):
    """Momentum confirmed by Polymarket orderbook imbalance.

    The thesis: when our Binance momentum signal says UP, and the Polymarket
    orderbook also has more money resting on the bid side (buyers > sellers),
    the trade is confirmed by two independent data sources.

    Book imbalance range: [-1, 1]
      +1 = all value on bid side (bullish)
      -1 = all value on ask side (bearish)
       0 = balanced

    Only trades when book agrees with signal direction:
      BUY_YES (expecting UP) requires book_imbalance > min_book_agreement
      BUY_NO (expecting DOWN) requires book_imbalance < -min_book_agreement

    This is live-only — backtest data doesn't have full orderbook depth.
    """
    lane_model_name: str = "book_confirmed"
    min_book_agreement: float = 0.10  # minimum |imbalance| for confirmation
    min_whale_ratio: float = 1.5  # whale must be 1.5x avg level to count
    require_whale_on_side: bool = False  # if True, also needs whale on our side

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Base momentum signal
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return sig

        # Need book data (live only)
        if snap.book_imbalance_ratio is None:
            return sig  # no book data, pass through unfiltered

        imb = snap.book_imbalance_ratio

        # Check book agrees with signal direction
        if sig.direction == "BUY_YES" and imb < self.min_book_agreement:
            return Signal("PASS", 0.0, 0.0)  # book doesn't confirm UP
        if sig.direction == "BUY_NO" and imb > -self.min_book_agreement:
            return Signal("PASS", 0.0, 0.0)  # book doesn't confirm DOWN

        # Optional: whale detection
        if self.require_whale_on_side:
            if sig.direction == "BUY_YES":
                whale = snap.book_whale_bid
                avg_size = (snap.book_bid_value or 0) / max(snap.book_n_bid_levels or 1, 1)
            else:
                whale = snap.book_whale_ask
                avg_size = (snap.book_ask_value or 0) / max(snap.book_n_ask_levels or 1, 1)
            if whale is not None and avg_size > 0 and whale < avg_size * self.min_whale_ratio:
                return Signal("PASS", 0.0, 0.0)  # no whale backing our side

        # Boost confidence based on how strong the book agreement is
        book_boost = min(abs(imb) * 0.5, 0.2)  # up to 0.2 confidence boost
        boosted_conf = round(min(sig.confidence + book_boost, 1.0), 4)

        return Signal(
            direction=sig.direction,
            edge=sig.edge,
            confidence=boosted_conf,
            fill_mode=sig.fill_mode,
            estimated_accuracy=sig.estimated_accuracy,
        )


@dataclass
class CompositeBookConfig(CompositeFilterConfig):
    """Composite filter + orderbook confirmation.

    Stacks all three dedup-validated filters (spread <= 2c, edge >= 0.10,
    entry >= 130s) with orderbook imbalance confirmation.
    """
    lane_model_name: str = "composite_book"
    min_book_agreement: float = 0.10

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Run composite filter first
        sig = super().generate_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return sig

        # Book confirmation gate
        if snap.book_imbalance_ratio is None:
            return sig  # no book data, pass through

        imb = snap.book_imbalance_ratio
        if sig.direction == "BUY_YES" and imb < self.min_book_agreement:
            return Signal("PASS", 0.0, 0.0)
        if sig.direction == "BUY_NO" and imb > -self.min_book_agreement:
            return Signal("PASS", 0.0, 0.0)

        return sig


# ---------------------------------------------------------------------------
# DATA-DRIVEN STRATEGIES (derived from 614 deduped live trades)
# All statistically significant with CI excluding zero.
# ---------------------------------------------------------------------------

@dataclass
class SweetSpotMidConfig(_SingleLaneStrategy):
    """Replay-validated sweet spot for 5m taker entries.

    The original 0.45-0.65 hypothesis did not survive taker replay. Tightening
    the upper bound to 0.55 and allowing cheap NO fills is the first range that
    stays positive on walk-forward.
    """

    lane_model_name: str = "sweet_spot_mid"
    min_entry_price: float | None = None
    max_entry_price: float = 0.50  # P1: tighter than default — mid-band strategy
    min_poly_mid: float = 0.45
    max_poly_mid: float = 0.55

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        mid = snap.poly_mid_at_entry
        if mid is None or mid < self.min_poly_mid or mid > self.max_poly_mid:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class SweetSpot60sConfig(SweetSpotMidConfig):
    """60s sweet-spot variant with the wider replay-validated band.

    Live orders still post when the recorder fires its global callback, so this
    improves signal selection rather than true live order timing.
    """

    lane_model_name: str = "sweet_spot_60s"
    entry_time_s: int = 60
    max_poly_mid: float = 0.60
    max_entry_price: float = 0.65  # P1: wider than default — 60s entry gets cheap fills

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 60


@dataclass
class SweetSpot60sSolConfig(SweetSpot60sConfig):
    """SOL-only replay-validated sweet-spot lane for extra high-quality volume."""

    lane_model_name: str = "sweet_spot_60s_sol"
    asset_allowlist: tuple[str, ...] = ("sol",)


@dataclass
class SweetSpot15mConfig(_SingleLaneStrategy):
    """15m windows at $0.50-0.70 with tight spread and high confidence.

    Data: 30 trades, 86.7% WR, $2.05/trade, CI [+$0.94, +$2.97]
    Frequency: ~15 trades/day
    """
    lane_model_name: str = "sweet_spot_15m"
    auto_flip_to_cheap_side: bool = False
    min_entry_price: float = 0.50
    max_entry_price: float = 0.70  # FIX: thesis is $0.50-0.70, not $0.80
    max_spread_at_create_c: float = 3.0
    min_signal_confidence: float = 0.50

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 15:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class XrpBtc15mConfig(_SingleLaneStrategy):
    """15m windows on XRP+BTC only at $0.50-0.70.

    Data: 27 trades, 88.9% WR, $2.49/trade, CI [+$1.37, +$3.41]
    Frequency: ~14 trades/day
    """
    lane_model_name: str = "xrp_btc_15m"
    auto_flip_to_cheap_side: bool = False
    min_entry_price: float = 0.50
    max_entry_price: float = 0.70  # FIX: thesis is $0.50-0.70
    asset_allowlist: tuple[str, ...] = ("xrp", "btc")

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 15:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class FullStackConfig(SweetSpot15mConfig):
    """SweetSpot15m + no toxic hours + no BNB/ETH.

    Data: 19 trades, 94.7% WR, $2.76/trade, CI [+$1.77, +$3.45]
    Frequency: ~10 trades/day
    """
    lane_model_name: str = "full_stack"
    asset_blocklist: tuple[str, ...] = ("bnb", "eth")  # FIX: was empty, Codex caught this
    blocked_hours: tuple[int, ...] = (1, 15, 16, 23)

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Hour filter
        from datetime import datetime, timezone as tz
        hour = datetime.fromtimestamp(snap.window_start_ms / 1000, tz=tz.utc).hour
        if hour in self.blocked_hours:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker)


@dataclass
class BuyNo15mConfig(_SingleLaneStrategy):
    """15m windows, BUY_NO direction only, $0.50-0.70.

    Data: 40 trades, 80.0% WR, $1.59/trade, CI [+$0.52, +$2.59]
    Frequency: ~20 trades/day
    """
    lane_model_name: str = "buy_no_15m"
    auto_flip_to_cheap_side: bool = False
    min_entry_price: float = 0.50
    max_entry_price: float = 0.70  # FIX: thesis is $0.50-0.70

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 15:
            return Signal("PASS", 0.0, 0.0)
        sig = self._generate_momentum_signal(snap, bias_tracker)
        if sig.direction != "BUY_NO":
            return Signal("PASS", 0.0, 0.0)
        return sig


@dataclass
class Hour12Config(_SingleLaneStrategy):
    """Trade only during hour 12 UTC (8pm Vietnam / US market volatility).

    Data: 42 trades, 52.4% WR, $6.24/trade, CI [+$2.11, +$10.97]
    Frequency: ~21 trades/day (concentrated in one hour)
    """
    lane_model_name: str = "hour_12_utc"
    auto_flip_to_cheap_side: bool = False

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        from datetime import datetime, timezone as tz
        hour = datetime.fromtimestamp(snap.window_start_ms / 1000, tz=tz.utc).hour
        if hour != 12:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class WinStreakConfig(_SingleLaneStrategy):
    """Only trade after the previous trade won. Exploits regime persistence.

    Data: 292 trades, 65.1% WR, $1.03/trade, CI [+$0.33, +$1.80]
    Frequency: ~146 trades/day (high volume)

    State: tracks last trade outcome. Defaults to 'won' on startup so the
    first trade isn't blocked.
    """
    lane_model_name: str = "win_streak"
    auto_flip_to_cheap_side: bool = False
    _last_won: bool = True  # default to True so first trade fires

    def record_outcome(self, won: bool) -> None:
        """Called by the engine after resolution to update streak state."""
        self._last_won = won

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if not self._last_won:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class LateEntry5mConfig(_SingleLaneStrategy):
    """5m trades only when entered late (50%+ into window) for more information.

    Data: entering after 150s on 5m gives 65% WR vs 48% at normal timing.
    The later entry sacrifices some time-to-resolution but gains signal clarity.
    Combined with $0.50-0.80 fill price filter.

    Frequency: ~26 trades/day
    """
    lane_model_name: str = "late_entry_5m"
    auto_flip_to_cheap_side: bool = False
    min_entry_price: float = 0.50
    max_entry_price: float = 0.80

    def __post_init__(self) -> None:
        super().__post_init__()
        # Override 5m entry to 150s (50% of window instead of 40%)
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 150

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.duration_minutes != 5:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


@dataclass
class CandleSniperConfig(_SingleLaneStrategy):
    """Weighted voting ensemble with structurally independent voters.

    Eleven computable voters from existing DecisionSnapshot fields:
      Core (Binance):
        1. Momentum              (w=0.30) — Binance price direction (anchor)
        2. Range position         (w=0.18) — where price sits in candle range
        3. Vol-norm move          (w=0.14) — z-score of move (regime-adjusted)
      Polymarket:
        4. Spread                 (w=0.08) — Polymarket spread tightness
        5. Book imbalance         (w=0.05) — Polymarket order flow (live-only)
        6. Book pressure velocity (w=0.03) — depth vs book agreement
      Computed:
        7.  CVD / OFI             (w=0.06) — order flow imbalance from taker volumes
        8.  Autocorrelation proxy (w=0.05) — directional efficiency of price move
        9.  Hurst proxy           (w=0.04) — vol expansion ratio (trending vs mean-rev)
        10. Heikin-Ashi proxy     (w=0.04) — candle body strength + direction
        11. Entropy proxy         (w=0.03) — kurtosis-based predictability score

    Six derivatives voters (calibrated to live data, return 0.0 in backtest):
        12. Funding rate          (w=0.04) — contrarian perp funding signal
        13. OI delta              (w=0.03) — open interest change confirmation
        14. Taker flow ratio      (w=0.03) — aggressive buy/sell ratio
        15. Smart money           (w=0.04) — top-trader vs retail divergence
        16. Coinbase premium      (w=0.03) — institutional flow proxy
        17. Liquidation cascade   (w=0.03) — forced selling/buying detection

    Phase 3 data-driven voters (bonus, same normalization as derivatives):
        18. Poly flow             (w=0.04) -- Polymarket CLOB buy/sell imbalance
        19. Poly whale            (w=0.03) -- large trade pressure on Polymarket
        20. Poly activity         (w=0.02) -- trade rate (direction-neutral)
        21. Fear & Greed          (w=0.02) -- contrarian sentiment (daily)
        22. Multi premium         (w=0.03) -- avg Coinbase + Kraken premium
        23. OI momentum           (w=0.02) -- open interest level trend

    Advanced signal voters (bonus):
        24. Futures basis          (w=0.03) -- contango/backwardation contrarian
        25. Cross breadth          (w=0.03) -- cross-asset directional breadth
        26. VPIN                   (w=0.03) -- informed trading probability (neutral)
        27. Spread velocity        (w=0.03) -- spread tightening trajectory (neutral)
        28. VWAP deviation         (w=0.03) -- price vs VWAP momentum confirm
        29. Deribit DVOL           (w=0.02) -- implied vol confidence (neutral)
        30. Deribit skew           (w=0.02) -- put/call skew sentiment
        31. IBIT GEX               (w=0.03) -- ETF gamma exposure regime
        32. Liq proximity          (w=0.02) -- liquidation cascade risk (neutral)
        33. Mempool                (w=0.02) -- on-chain activity (neutral)
        34. OI acceleration        (w=0.02) -- OI 2nd derivative conviction
        35. Chainlink basis        (w=0.02) -- centralized vs oracle divergence

    Options-derived voters (bonus):
        36. Term structure          (w=0.03) -- IV term slope inversion
        37. Max pain gravity        (w=0.02) -- distance from max pain pull
        38. Skew acceleration       (w=0.02) -- put/call skew rate of change
        39. Wall asymmetry          (w=0.02) -- OI wall distance asymmetry

    Momentum is the anchor: if dead zone, entire lane passes.
    Backtest-safe: All voters return 0.0 when required fields are None.
    Derivatives & Phase 3 voters are bonus: their 0.0 scores don't affect base score.
    """

    lane_model_name: str = "candle_sniper"

    # --- Adaptive weight manager (Phase 1) ---
    # Set via constructor or startup code. When None, static weights are used.
    # Gated behind ADAPTIVE_WEIGHTS_ENABLED env var.
    weight_manager: VoterWeightManager | None = field(default=None, repr=False)
    _last_voter_scores: dict[str, tuple[float, str]] | None = field(
        default=None, init=False, repr=False, compare=False,
    )
    _last_regime_state: Any | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    # --- Entry at 30s: avg fill $0.54 vs $0.70 at 120s ---
    # The edge is in fill price. At 30s the Poly book just populated
    # and prices are near $0.50-0.55. By 120s the market has repriced.
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 30
            self.duration_overrides[5]["flatten_time_s"] = 270

    # --- Core voter weights (sum of base 11 = 1.0) ---
    w_momentum: float = 0.30
    w_range: float = 0.08
    w_vol_norm: float = 0.14
    w_spread: float = 0.08
    w_book: float = 0.05
    w_book_velocity: float = 0.00
    w_cvd: float = 0.06
    w_autocorr: float = 0.05
    w_hurst: float = 0.04
    w_ha: float = 0.04
    w_entropy: float = 0.03

    # --- Derivatives voter weights (dormant until data wired) ---
    w_funding: float = 0.04
    w_oi_delta: float = 0.03
    w_taker_flow: float = 0.03
    w_smart_money: float = 0.04
    w_coinbase_premium: float = 0.03
    w_liq_cascade: float = 0.03

    # --- Phase 3: New data-driven voters ---
    w_poly_flow: float = 0.04
    w_poly_whale: float = 0.03
    w_poly_activity: float = 0.02   # direction-neutral
    w_fear_greed: float = 0.02
    w_multi_premium: float = 0.03
    w_oi_momentum: float = 0.02

    # --- Advanced signal voters ---
    w_futures_basis: float = 0.03
    w_cross_breadth: float = 0.03
    w_vpin: float = 0.03
    w_spread_velocity: float = 0.03
    w_vwap_deviation: float = 0.03
    w_deribit_dvol: float = 0.02    # direction-neutral
    w_deribit_skew: float = 0.02
    w_ibit_gex: float = 0.03
    w_liq_proximity: float = 0.02
    w_mempool: float = 0.02
    w_oi_accel: float = 0.02
    w_chainlink_basis: float = 0.02
    w_term_structure: float = 0.03
    w_max_pain: float = 0.02
    w_skew_accel: float = 0.02
    w_wall_asymmetry: float = 0.02

    # Gate thresholds
    momentum_dead_zone_bps: float = 3.0   # lower for 30s entry (less data, need more signals)
    min_range_bps: float = 3.0
    spread_ref_c: float = 10.0       # spread at or above this -> voter score = -1.0
    vol_z_scale: float = 3.0          # z-score at which vol voter saturates
    min_weighted_score: float = 0.50  # feature selection: 3+ indicators unanimous = 83% WR at 30s fills

    # Regime router (optional — None = disabled, no regime gating)
    regime_router: RegimeRouter | None = None

    # ------------------------------------------------------------------
    # Original 5 voters
    # ------------------------------------------------------------------

    def _voter_momentum(self, snap: DecisionSnapshot) -> float:
        if snap.px_open <= 0.0:
            return 0.0
        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        if abs(move_bps) < self.momentum_dead_zone_bps:
            return 0.0
        sign = 1.0 if move_bps > 0 else -1.0
        return round(sign * min(abs(move_bps) / 20.0, 1.0), 4)

    def _voter_range_position(self, snap: DecisionSnapshot) -> float:
        if snap.range_position_at_entry is None:
            return 0.0
        if snap.px_range_bps_to_entry is not None and snap.px_range_bps_to_entry < self.min_range_bps:
            return 0.0
        return round((snap.range_position_at_entry - 0.5) * 2.0, 4)

    def _voter_vol_normalized_move(self, snap: DecisionSnapshot) -> float:
        if snap.px_open <= 0.0 or snap.realized_vol_to_entry <= 0.0:
            return 0.0
        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        z = abs(move_bps) / max(snap.realized_vol_to_entry * 10000.0, 1e-6)
        sign = 1.0 if move_bps > 0 else -1.0
        return round(sign * min(z / self.vol_z_scale, 1.0), 4)

    def _voter_spread(self, snap: DecisionSnapshot) -> float:
        if snap.poly_spread_cents is None:
            return 0.0
        raw = (self.spread_ref_c - snap.poly_spread_cents) / self.spread_ref_c
        return round(max(min(raw, 1.0), -1.0), 4)

    def _voter_book_imbalance(self, snap: DecisionSnapshot) -> float:
        if snap.book_imbalance_ratio is None:
            return 0.0
        return round(max(min(snap.book_imbalance_ratio, 1.0), -1.0), 4)

    # ------------------------------------------------------------------
    # New computed voters (6-11)
    # ------------------------------------------------------------------

    def _voter_cvd(self, snap: DecisionSnapshot) -> float:
        """Order Flow Imbalance from taker buy/sell volumes."""
        if snap.taker_buy_vol is None or snap.taker_sell_vol is None:
            return 0.0
        total = snap.taker_buy_vol + snap.taker_sell_vol
        if total <= 0.0:
            return 0.0
        ofi = (snap.taker_buy_vol - snap.taker_sell_vol) / total
        return round(max(min(ofi, 1.0), -1.0), 4)

    def _voter_autocorr_proxy(self, snap: DecisionSnapshot) -> float:
        """Directional efficiency: abs(close - open) / (high - low).

        Values near 1.0 = clean trend (high autocorrelation).
        Values near 0.0 = choppy (low autocorrelation).
        Score: (efficiency - 0.5) * 2, clamped to [-1, 1].
        """
        if (snap.px_high_to_entry is None or snap.px_low_to_entry is None
                or snap.px_open <= 0.0):
            return 0.0
        candle_range = snap.px_high_to_entry - snap.px_low_to_entry
        if candle_range <= 0.0:
            return 0.0
        efficiency = abs(snap.px_at_entry - snap.px_open) / candle_range
        score = (efficiency - 0.5) * 2.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_hurst_proxy(self, snap: DecisionSnapshot) -> float:
        """Vol expansion ratio as Hurst exponent proxy.

        realized / ewma > 1.2 -> trending (H > 0.5)
        realized / ewma < 0.8 -> mean-reverting (H < 0.5)
        Score: clamp((ratio - 1.0) * 2.5, -1.0, 1.0)
        """
        if (snap.ewma_vol_to_entry is None or snap.ewma_vol_to_entry <= 0.0
                or snap.realized_vol_to_entry <= 0.0):
            return 0.0
        ratio = snap.realized_vol_to_entry / snap.ewma_vol_to_entry
        score = (ratio - 1.0) * 2.5
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_ha_proxy(self, snap: DecisionSnapshot) -> float:
        """Heikin-Ashi proxy: candle body strength * direction.

        body_ratio = abs(close - open) / (high - low)
        Strong body in momentum direction = positive.
        """
        if (snap.px_high_to_entry is None or snap.px_low_to_entry is None
                or snap.px_open <= 0.0):
            return 0.0
        candle_range = snap.px_high_to_entry - snap.px_low_to_entry
        if candle_range <= 0.0:
            return 0.0
        body_ratio = abs(snap.px_at_entry - snap.px_open) / candle_range
        direction_sign = 1.0 if snap.px_at_entry >= snap.px_open else -1.0
        return round(max(min(body_ratio * direction_sign, 1.0), -1.0), 4)

    def _voter_entropy_proxy(self, snap: DecisionSnapshot) -> float:
        """Kurtosis-based predictability score.

        Low kurtosis (< 3) -> structured -> positive (more predictable).
        High kurtosis (> 6) -> chaotic -> negative.
        Formula: clamp((3.0 - kurtosis) / 3.0, -1.0, 1.0)
        """
        if snap.excess_kurtosis_to_entry is None:
            return 0.0
        score = (3.0 - snap.excess_kurtosis_to_entry) / 3.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_book_velocity(self, snap: DecisionSnapshot) -> float:
        """Book pressure velocity: agreement between full-book and top-of-book.

        If book_imbalance_ratio and depth_imbalance_at_entry agree (same sign),
        consistent pressure -> average of both. If divergent -> closer to 0.
        """
        if snap.book_imbalance_ratio is None or snap.depth_imbalance_at_entry is None:
            return 0.0
        book = max(min(snap.book_imbalance_ratio, 1.0), -1.0)
        depth = max(min(snap.depth_imbalance_at_entry, 1.0), -1.0)
        if (book > 0 and depth > 0) or (book < 0 and depth < 0):
            # Agreement: average
            score = (book + depth) / 2.0
        else:
            # Divergent: dampen toward 0
            score = (book + depth) / 4.0
        return round(max(min(score, 1.0), -1.0), 4)

    # ------------------------------------------------------------------
    # Derivatives voters (12-17) — calibrated to live data
    # ------------------------------------------------------------------

    def _voter_funding_rate(self, snap: DecisionSnapshot) -> float:
        """Contrarian perp funding rate signal.

        Positive funding > 0.01% = crowded long = bias SHORT.
        Negative funding < -0.005% = bias LONG.
        Typical range: -0.0001 to +0.0003.
        Normalised so 0.03% funding -> score -1.0 (strong short bias).
        """
        funding = getattr(snap, "funding_rate", None)
        if funding is None:
            return 0.0
        # Contrarian: negate and normalise against 0.03% full-scale
        score = -funding / 0.0003
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_oi_delta(self, snap: DecisionSnapshot) -> float:
        """OI delta confirmation: rising OI + price move = conviction.

        Combines OI change direction with price direction:
        - Price up + OI rising  -> +1 (conviction, continuation)
        - Price up + OI falling -> -1 (positions closing, reversal risk)
        - Price down + OI rising  -> -1 (shorts piling on)
        - Price down + OI falling -> +1 (shorts covering, reversal)
        Magnitude scaled: 2% OI change = full score.
        """
        oi_pct = getattr(snap, "oi_delta_5m_pct", None)
        if oi_pct is None:
            return 0.0
        # Determine price direction from snap
        price_up = snap.px_at_entry >= snap.px_open
        # Magnitude capped at 1.0 (2% OI change = full conviction)
        abs_oi = min(abs(oi_pct) / 2.0, 1.0)
        if oi_pct >= 0:
            # OI rising: confirms if price up, contradicts if price down
            sign = 1.0 if price_up else -1.0
        else:
            # OI falling: reversal signal if price down (shorts covering),
            # bearish if price up (longs exiting)
            sign = 1.0 if not price_up else -1.0
        score = sign * abs_oi
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_taker_flow(self, snap: DecisionSnapshot) -> float:
        """Taker buy/sell ratio: aggressive directional flow.

        Normal range 0.4-1.6, centred on 1.0.
        ratio > 1.1 = aggressive buying = bullish.
        ratio < 0.9 = aggressive selling = bearish.
        Normalised so 1.3 ratio -> score +1.0.
        """
        ratio = getattr(snap, "taker_buy_sell_ratio", None)
        if ratio is None:
            return 0.0
        # Centre on 1.0, full scale at +/-0.3 deviation
        score = (ratio - 1.0) / 0.3
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_smart_money(self, snap: DecisionSnapshot) -> float:
        """Smart money divergence: top traders vs global positioning.

        Both ratios ~0.50 (50% long). Divergence matters:
        - top > glob by 10pp: strong LONG (smart money more bullish)
        - top < glob by 10pp: strong SHORT (smart money disagrees)
        Normalised so 10 percentage-point divergence = full score.
        """
        top = getattr(snap, "top_trader_position_long_ratio", None)
        glob = getattr(snap, "global_long_ratio", None)
        if top is None or glob is None:
            return 0.0
        # 10pp divergence = full score
        divergence = (top - glob) / 0.10
        return round(max(min(divergence, 1.0), -1.0), 4)

    def _voter_coinbase_premium(self, snap: DecisionSnapshot) -> float:
        """Coinbase premium: institutional flow proxy.

        Premium typically ranges -10 to +30 bps.
        15 bps = full score (+1.0).
        """
        premium = getattr(snap, "coinbase_premium_bps", None)
        if premium is None:
            return 0.0
        # 15 bps premium = full score
        score = premium / 15.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_liq_cascade(self, snap: DecisionSnapshot) -> float:
        """Liquidation cascade: forced selling/buying detection.

        Uses absolute volume with a significance threshold (100K USD/5min).
        Short liqs = forced buying = bullish.
        Long liqs = forced selling = bearish.
        When both are 0, score = 0 (no signal).
        """
        liq_long = getattr(snap, "liq_long_volume_5m", None)
        liq_short = getattr(snap, "liq_short_volume_5m", None)
        if liq_long is None or liq_short is None:
            return 0.0
        # 100K USD in 5min is a significant liquidation event
        threshold = 100_000.0
        score = (liq_short - liq_long) / threshold
        return round(max(min(score, 1.0), -1.0), 4)

    # ------------------------------------------------------------------
    # Phase 3 voters (18-23) — consume unused DecisionSnapshot fields
    # ------------------------------------------------------------------

    def _voter_poly_flow(self, snap: DecisionSnapshot) -> float:
        """Polymarket buy/sell imbalance from CLOB trade flow."""
        imbalance = getattr(snap, "poly_buy_sell_imbalance", None)
        if imbalance is None:
            return 0.0
        # Imbalance range is [-1, 1]. Scale by 2x to make 0.5 imbalance = full score
        score = imbalance / 0.5
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_poly_whale(self, snap: DecisionSnapshot) -> float:
        """Whale trade direction on Polymarket CLOB."""
        whale_buy = getattr(snap, "poly_whale_buy_vol", None)
        whale_sell = getattr(snap, "poly_whale_sell_vol", None)
        if whale_buy is None or whale_sell is None:
            return 0.0
        total = whale_buy + whale_sell
        if total <= 0:
            return 0.0
        net = (whale_buy - whale_sell) / total
        return round(max(min(net / 0.5, 1.0), -1.0), 4)

    def _voter_poly_activity(self, snap: DecisionSnapshot) -> float:
        """Polymarket trade rate -- direction-neutral confidence signal."""
        tpm = getattr(snap, "poly_trades_per_min", None)
        if tpm is None:
            return 0.0
        # 10+ trades/min = full confidence. Scale linearly.
        return round(min(tpm / 10.0, 1.0), 4)

    def _voter_fear_greed(self, snap: DecisionSnapshot) -> float:
        """Fear & Greed Index contrarian signal."""
        fgi = getattr(snap, "fear_greed_index", None)
        if fgi is None:
            return 0.0
        # FGI 0-100. Extreme fear (<20) = contrarian LONG. Extreme greed (>80) = SHORT.
        score = (50.0 - fgi) / 30.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_multi_premium(self, snap: DecisionSnapshot) -> float:
        """Average of Coinbase + Kraken premium for more robust institutional signal."""
        cb = getattr(snap, "coinbase_premium_bps", None)
        kr = getattr(snap, "kraken_premium_bps", None)
        premiums = [p for p in (cb, kr) if p is not None]
        if not premiums:
            return 0.0
        avg_premium = sum(premiums) / len(premiums)
        # 15bps premium = full score
        score = avg_premium / 15.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_oi_momentum(self, snap: DecisionSnapshot) -> float:
        """Open interest level context -- rising OI = strong conviction."""
        oi = getattr(snap, "open_interest_usd", None)
        oi_delta = getattr(snap, "oi_delta_5m_pct", None)
        if oi is None or oi_delta is None:
            return 0.0
        # Large OI + rising = conviction. Use delta pct directly as signal.
        # 2% OI change in 5min is very significant
        score = oi_delta / 2.0
        return round(max(min(score, 1.0), -1.0), 4)

    # ------------------------------------------------------------------
    # Advanced signal voters (24-35)
    # ------------------------------------------------------------------

    def _voter_futures_basis(self, snap: DecisionSnapshot) -> float:
        """Futures basis (contango/backwardation) -- contrarian.

        Positive basis (mark > index) = futures premium = crowded longs = mild bearish.
        Scale: 20bps basis = full contrarian score.
        """
        basis = getattr(snap, "futures_basis_bps", None)
        if basis is None:
            return 0.0
        # Contrarian: positive basis -> negative score (bearish lean)
        score = -basis / 20.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_cross_breadth(self, snap: DecisionSnapshot) -> float:
        """Cross-asset breadth -- how many of 6 assets moving same direction.

        Breadth 5-6 = broad rally = strong bullish. Breadth 0-1 = broad selloff.
        Neutral at 3.
        """
        breadth = getattr(snap, "cross_asset_breadth", None)
        if breadth is None:
            return 0.0
        # Center at 3: breadth 6 -> +1.0, breadth 0 -> -1.0
        score = (breadth - 3.0) / 3.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_vpin(self, snap: DecisionSnapshot) -> float:
        """VPIN -- Volume-Synchronized Probability of Informed Trading.

        High VPIN (>0.5) = toxic flow, informed traders active.
        Direction-neutral confidence amplifier.
        """
        vpin = getattr(snap, "vpin", None)
        if vpin is None:
            return 0.0
        # High VPIN = high confidence in direction (whatever it is)
        # Scale: VPIN 0.7 -> 1.0 (strong signal), VPIN 0.3 -> 0.0 (noise)
        score = (vpin - 0.3) / 0.4
        return round(max(min(score, 1.0), 0.0), 4)

    def _voter_spread_velocity(self, snap: DecisionSnapshot) -> float:
        """Spread trajectory -- tightening = more confidence.

        Negative slope (spread narrowing) = positive score.
        """
        vel = getattr(snap, "spread_velocity_cps", None)
        if vel is None:
            return 0.0
        # Tightening (negative velocity) is bullish for signal quality
        # 0.05 cents/sec tightening = full score
        score = -vel / 0.05
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_vwap_deviation(self, snap: DecisionSnapshot) -> float:
        """VWAP deviation -- price above VWAP confirms momentum.

        Positive deviation = price running ahead of average = momentum.
        10bps deviation = full score.
        """
        dev = getattr(snap, "vwap_deviation_bps", None)
        if dev is None:
            return 0.0
        score = dev / 10.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_deribit_dvol(self, snap: DecisionSnapshot) -> float:
        """Deribit implied volatility -- direction-neutral confidence.

        High IV = more movement expected = more edge available.
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        dvol = getattr(snap, "deribit_dvol", None)
        if dvol is None:
            return 0.0
        # DVOL typically 40-100. Above 60 = elevated, favor trading.
        # Below 40 = quiet, less opportunity.
        score = (dvol - 50.0) / 40.0
        return round(max(min(score, 1.0), 0.0), 4)

    def _voter_deribit_skew(self, snap: DecisionSnapshot) -> float:
        """Deribit put/call skew -- options directional sentiment.

        Negative skew (put IV > call IV) = market hedging downside = bearish.
        Positive skew = bullish sentiment.
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        skew = getattr(snap, "deribit_put_call_skew", None)
        if skew is None:
            return 0.0
        # Scale: 10% skew = full score
        score = skew / 10.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_ibit_gex(self, snap: DecisionSnapshot) -> float:
        """IBIT Gamma Exposure -- regime indicator from ETF options.

        Positive GEX = dealers suppress moves (mean-reversion).
        Negative GEX = dealers amplify moves (momentum).
        For a momentum-based bot, negative GEX is favorable.
        """
        gex = getattr(snap, "ibit_gex", None)
        if gex is None:
            return 0.0
        # Negative GEX = momentum-friendly = positive score
        # Normalize: $1B GEX = full score
        score = -gex / 1_000_000_000.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_liq_proximity(self, snap: DecisionSnapshot) -> float:
        """Liquidation proximity -- close to cascade = risk.

        Small proximity = high risk of cascade = reduce confidence.
        """
        prox = getattr(snap, "liq_proximity_pct", None)
        if prox is None:
            return 0.0
        # Proximity < 2% = very risky (-1.0), > 5% = safe (0.0)
        # Only produces negative scores (risk-off signal)
        if prox >= 5.0:
            return 0.0
        score = (prox - 5.0) / 3.0  # 2% -> -1.0, 5% -> 0.0
        return round(max(min(score, 0.0), -1.0), 4)

    def _voter_mempool(self, snap: DecisionSnapshot) -> float:
        """Mempool pressure -- on-chain activity indicator.

        High mempool congestion = active whale movement = volatile conditions.
        Direction-neutral -- high activity = more confidence in signal.
        """
        tx_count = getattr(snap, "mempool_tx_count", None)
        if tx_count is None:
            return 0.0
        # Normal: ~20-40K unconfirmed. >60K = congested.
        # Treat as direction-neutral confidence: moderate activity is best.
        if tx_count > 80000:
            return 0.0  # Extreme congestion = unpredictable, no signal
        score = min(tx_count / 50000.0, 1.0)
        return round(score, 4)

    def _voter_chainlink_basis(self, snap: DecisionSnapshot) -> float:
        """Chainlink-Binance oracle basis — on-chain vs centralized divergence.

        Large divergence (Chainlink lagging) = fast-moving market = volatile.
        Direction: if Binance > Chainlink, price is running up (bullish).
        """
        cl = getattr(snap, "chainlink_open", None)
        px = snap.px_at_entry
        if cl is None or cl <= 0 or px is None or px <= 0:
            return 0.0
        # Basis in bps: (binance - chainlink) / chainlink * 10000
        basis_bps = (px - cl) / cl * 10000.0
        # 10bps divergence = full score
        score = basis_bps / 10.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_term_structure(self, snap: DecisionSnapshot) -> float:
        """IV term structure slope -- inverted = imminent move expected.

        Negative slope (inverted) = near-term IV > far-term = market expects
        move NOW. For momentum bot, this confirms direction. Positive slope
        (normal) = calm = neutral.
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        slope = getattr(snap, "deribit_term_slope", None)
        if slope is None:
            return 0.0
        # Inverted (negative slope) -> positive score (confirms momentum)
        # 0.5 IV points/day inversion = full score
        score = -slope / 0.5
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_max_pain_gravity(self, snap: DecisionSnapshot) -> float:
        """Max pain gravitational pull -- price tends toward max pain near expiry.

        Price above max pain = gravitational pull down (bearish for BUY_YES).
        Price below max pain = pull up (bullish).
        Distance scaled: 2% = full directional score.
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        dist = getattr(snap, "deribit_max_pain_dist_pct", None)
        if dist is None:
            return 0.0
        # Positive dist = price above max pain = bearish pull
        # Negative dist = price below max pain = bullish pull
        score = -dist / 2.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_skew_accel(self, snap: DecisionSnapshot) -> float:
        """Put/call skew acceleration -- rising put demand = increasing fear.

        Positive skew accel = call IV rising faster (bullish sentiment building).
        Negative skew accel = put IV rising faster (fear increasing = bearish).
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        accel = getattr(snap, "deribit_skew_accel", None)
        if accel is None:
            return 0.0
        # 2% skew change per minute = full score
        score = accel / 2.0
        return round(max(min(score, 1.0), -1.0), 4)

    def _voter_wall_asymmetry(self, snap: DecisionSnapshot) -> float:
        """High-OI wall distance asymmetry.

        Positive values mean the nearest call wall is farther away than the
        nearest put wall, leaving more room to the upside.
        """
        if not _deribit_metrics_fresh(snap):
            return 0.0
        asymmetry = getattr(snap, "deribit_wall_asymmetry", None)
        if asymmetry is None:
            return 0.0
        return round(max(min(asymmetry, 1.0), -1.0), 4)

    def _voter_oi_accel(self, snap: DecisionSnapshot) -> float:
        """OI acceleration (2nd derivative) -- conviction accelerating.

        Positive acceleration = OI growing faster = strengthening conviction.
        Aligns with momentum direction.
        """
        accel = getattr(snap, "oi_acceleration", None)
        if accel is None:
            return 0.0
        # 0.5% acceleration in 5min = full score
        score = accel / 0.5
        return round(max(min(score, 1.0), -1.0), 4)

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    def _gather_base_weights(self) -> dict[str, float]:
        """Collect all 39 static voter weights into a dict."""
        return {
            "momentum": self.w_momentum,
            "range_position": self.w_range,
            "vol_normalized_move": self.w_vol_norm,
            "spread": self.w_spread,
            "book_imbalance": self.w_book,
            "book_velocity": self.w_book_velocity,
            "cvd": self.w_cvd,
            "autocorr": self.w_autocorr,
            "hurst": self.w_hurst,
            "ha": self.w_ha,
            "entropy": self.w_entropy,
            "funding": self.w_funding,
            "oi_delta": self.w_oi_delta,
            "taker_flow": self.w_taker_flow,
            "smart_money": self.w_smart_money,
            "coinbase_premium": self.w_coinbase_premium,
            "liq_cascade": self.w_liq_cascade,
            "poly_flow": self.w_poly_flow,
            "poly_whale": self.w_poly_whale,
            "poly_activity": self.w_poly_activity,
            "fear_greed": self.w_fear_greed,
            "multi_premium": self.w_multi_premium,
            "oi_momentum": self.w_oi_momentum,
            "futures_basis": self.w_futures_basis,
            "cross_breadth": self.w_cross_breadth,
            "vpin": self.w_vpin,
            "spread_velocity": self.w_spread_velocity,
            "vwap_deviation": self.w_vwap_deviation,
            "deribit_dvol": self.w_deribit_dvol,
            "deribit_skew": self.w_deribit_skew,
            "ibit_gex": self.w_ibit_gex,
            "liq_proximity": self.w_liq_proximity,
            "mempool": self.w_mempool,
            "oi_accel": self.w_oi_accel,
            "chainlink_basis": self.w_chainlink_basis,
            "term_structure": self.w_term_structure,
            "max_pain": self.w_max_pain,
            "skew_accel": self.w_skew_accel,
            "wall_asymmetry": self.w_wall_asymmetry,
        }

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        self._last_voter_scores = None
        self._last_regime_state = None
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)

        mom_score = self._voter_momentum(snap)
        if mom_score == 0.0:
            return Signal("PASS", 0.0, 0.0)

        # Regime classification (after momentum gate, before voter scoring)
        regime_state = None
        regime_sizing = 1.0
        if self.regime_router is not None:
            regime_state = self.regime_router.classify(snap)
            self._last_regime_state = regime_state
            regime_sizing = regime_state.sizing_multiplier

        direction = "BUY_YES" if mom_score > 0 else "BUY_NO"
        direction_sign = 1.0 if direction == "BUY_YES" else -1.0

        # Original voters
        range_score = self._voter_range_position(snap)
        vol_score = self._voter_vol_normalized_move(snap)
        spread_score = self._voter_spread(snap)
        book_score = self._voter_book_imbalance(snap)

        # New computed voters
        cvd_score = self._voter_cvd(snap)
        autocorr_score = self._voter_autocorr_proxy(snap)
        hurst_score = self._voter_hurst_proxy(snap)
        ha_score = self._voter_ha_proxy(snap)
        entropy_score = self._voter_entropy_proxy(snap)
        book_vel_score = self._voter_book_velocity(snap)

        # Derivatives voters (bonus — only contribute when data is wired)
        funding_score = self._voter_funding_rate(snap)
        oi_score = self._voter_oi_delta(snap)
        taker_score = self._voter_taker_flow(snap)
        smart_score = self._voter_smart_money(snap)
        cb_score = self._voter_coinbase_premium(snap)
        liq_score = self._voter_liq_cascade(snap)

        # Phase 3: New data-driven voters
        poly_flow_score = self._voter_poly_flow(snap)
        poly_whale_score = self._voter_poly_whale(snap)
        poly_activity_score = self._voter_poly_activity(snap)
        fear_greed_score = self._voter_fear_greed(snap)
        multi_premium_score = self._voter_multi_premium(snap)
        oi_momentum_score = self._voter_oi_momentum(snap)

        # --- Advanced signal voters ---
        futures_basis_score = self._voter_futures_basis(snap)
        cross_breadth_score = self._voter_cross_breadth(snap)
        vpin_score = self._voter_vpin(snap)
        spread_vel_score = self._voter_spread_velocity(snap)
        vwap_dev_score = self._voter_vwap_deviation(snap)
        deribit_dvol_score = self._voter_deribit_dvol(snap)
        deribit_skew_score = self._voter_deribit_skew(snap)
        ibit_gex_score = self._voter_ibit_gex(snap)
        liq_prox_score = self._voter_liq_proximity(snap)
        mempool_score = self._voter_mempool(snap)
        oi_accel_score = self._voter_oi_accel(snap)
        chainlink_basis_score = self._voter_chainlink_basis(snap)
        term_structure_score = self._voter_term_structure(snap)
        max_pain_score = self._voter_max_pain_gravity(snap)
        skew_accel_score = self._voter_skew_accel(snap)
        wall_asymmetry_score = self._voter_wall_asymmetry(snap)

        # -- Adaptive weights path --
        # Collect all voter raw scores (direction-adjusted) for weight manager
        all_voter_scores = {
            "momentum": abs(mom_score),
            "range_position": range_score * direction_sign,
            "vol_normalized_move": vol_score * direction_sign,
            "spread": spread_score,
            "book_imbalance": book_score * direction_sign,
            "book_velocity": book_vel_score * direction_sign,
            "cvd": cvd_score * direction_sign,
            "autocorr": autocorr_score,
            "hurst": hurst_score,
            "ha": ha_score * direction_sign,
            "entropy": entropy_score,
            "funding": funding_score * direction_sign,
            "oi_delta": oi_score * direction_sign,
            "taker_flow": taker_score * direction_sign,
            "smart_money": smart_score * direction_sign,
            "coinbase_premium": cb_score * direction_sign,
            "liq_cascade": liq_score * direction_sign,
            "poly_flow": poly_flow_score * direction_sign,
            "poly_whale": poly_whale_score * direction_sign,
            "poly_activity": poly_activity_score,       # direction-neutral
            "fear_greed": fear_greed_score * direction_sign,
            "multi_premium": multi_premium_score * direction_sign,
            "oi_momentum": oi_momentum_score * direction_sign,
            "futures_basis": futures_basis_score * direction_sign,
            "cross_breadth": cross_breadth_score * direction_sign,
            "vpin": vpin_score,                                    # direction-neutral
            "spread_velocity": spread_vel_score,                   # direction-neutral
            "vwap_deviation": vwap_dev_score * direction_sign,
            "deribit_dvol": deribit_dvol_score,                    # direction-neutral
            "deribit_skew": deribit_skew_score * direction_sign,
            "ibit_gex": ibit_gex_score * direction_sign,
            "liq_proximity": liq_prox_score,                       # risk-off only
            "mempool": mempool_score,                              # direction-neutral
            "oi_accel": oi_accel_score * direction_sign,
            "chainlink_basis": chainlink_basis_score * direction_sign,
            "term_structure": term_structure_score * direction_sign,
            "max_pain": max_pain_score * direction_sign,
            "skew_accel": skew_accel_score * direction_sign,
            "wall_asymmetry": wall_asymmetry_score * direction_sign,
        }

        # Determine which weights to use
        use_dynamic = (
            self.weight_manager is not None
            and adaptive_weights_enabled()
        )

        # Bonus voter names for normalization (derivatives + Phase 3)
        # These only contribute when non-zero; their weight is added to the
        # active denominator only when they fire.
        _deriv_voter_names = {
            "funding", "oi_delta", "taker_flow",
            "smart_money", "coinbase_premium", "liq_cascade",
            "poly_flow", "poly_whale", "poly_activity",
            "fear_greed", "multi_premium", "oi_momentum",
            "futures_basis", "cross_breadth", "vpin",
            "spread_velocity", "vwap_deviation", "deribit_dvol",
            "deribit_skew", "ibit_gex", "liq_proximity",
            "mempool", "oi_accel", "chainlink_basis",
            "term_structure", "max_pain", "skew_accel", "wall_asymmetry",
        }

        if use_dynamic:
            base_weights = self._gather_base_weights()
            weights = self.weight_manager.get_dynamic_weights(base_weights)

            # Dynamic path: all voters scored through the adjusted weights dict.
            weighted_score = 0.0
            deriv_weight_used = 0.0
            for vname, vscore in all_voter_scores.items():
                w = weights.get(vname, 0.0)
                if vname in _deriv_voter_names:
                    if vscore != 0.0:
                        weighted_score += w * vscore
                        deriv_weight_used += w
                else:
                    weighted_score += w * vscore

            # Renormalize: dynamic weights sum to 1.0 across all voters,
            # but only active bonus/derivatives contributors add weight.
            base_weight_sum = sum(
                w for vname, w in weights.items()
                if vname not in _deriv_voter_names
            )
            total_active_weight = base_weight_sum + deriv_weight_used
            if total_active_weight > 0 and total_active_weight != 1.0:
                weighted_score /= total_active_weight
        else:
            # Static path (original logic, untouched)
            weighted_score = (
                self.w_momentum * abs(mom_score)
                + self.w_range * range_score * direction_sign
                + self.w_vol_norm * vol_score * direction_sign
                + self.w_spread * spread_score
                + self.w_book * book_score * direction_sign
                + self.w_book_velocity * book_vel_score * direction_sign
                + self.w_cvd * cvd_score * direction_sign
                + self.w_autocorr * autocorr_score   # direction-neutral (trending = good)
                + self.w_hurst * hurst_score          # direction-neutral (expanding vol = good)
                + self.w_ha * ha_score * direction_sign
                + self.w_entropy * entropy_score      # direction-neutral (predictable = good)
            )

            # Bonus voters: (weight, raw_score, directional?)
            # directional=True means multiply by direction_sign
            bonus_contributions = [
                (self.w_funding, funding_score, True),
                (self.w_oi_delta, oi_score, True),
                (self.w_taker_flow, taker_score, True),
                (self.w_smart_money, smart_score, True),
                (self.w_coinbase_premium, cb_score, True),
                (self.w_liq_cascade, liq_score, True),
                # Phase 3 voters
                (self.w_poly_flow, poly_flow_score, True),
                (self.w_poly_whale, poly_whale_score, True),
                (self.w_poly_activity, poly_activity_score, False),  # direction-neutral
                (self.w_fear_greed, fear_greed_score, True),
                (self.w_multi_premium, multi_premium_score, True),
                (self.w_oi_momentum, oi_momentum_score, True),
                # Advanced voters
                (self.w_futures_basis, futures_basis_score, True),
                (self.w_cross_breadth, cross_breadth_score, True),
                (self.w_vpin, vpin_score, False),              # direction-neutral
                (self.w_spread_velocity, spread_vel_score, False),  # direction-neutral
                (self.w_vwap_deviation, vwap_dev_score, True),
                (self.w_deribit_dvol, deribit_dvol_score, False),  # direction-neutral
                (self.w_deribit_skew, deribit_skew_score, True),
                (self.w_ibit_gex, ibit_gex_score, True),
                (self.w_liq_proximity, liq_prox_score, False),  # risk-off only
                (self.w_mempool, mempool_score, False),  # direction-neutral
                (self.w_oi_accel, oi_accel_score, True),
                (self.w_chainlink_basis, chainlink_basis_score, True),
                # Options-derived voters
                (self.w_term_structure, term_structure_score, True),
                (self.w_max_pain, max_pain_score, True),
                (self.w_skew_accel, skew_accel_score, True),
                (self.w_wall_asymmetry, wall_asymmetry_score, True),
            ]
            deriv_bonus = 0.0
            deriv_weight_used = 0.0
            for w, score, directional in bonus_contributions:
                if score != 0.0:
                    deriv_bonus += w * score * (direction_sign if directional else 1.0)
                    deriv_weight_used += w
            weighted_score += deriv_bonus

            base_weight_sum = (
                self.w_momentum + self.w_range + self.w_vol_norm + self.w_spread
                + self.w_book + self.w_book_velocity + self.w_cvd + self.w_autocorr
                + self.w_hurst + self.w_ha + self.w_entropy
            )
            total_active_weight = base_weight_sum + deriv_weight_used
            if total_active_weight > 0 and total_active_weight != 1.0:
                weighted_score /= total_active_weight

        # Apply regime-aware min score (DEAD_ZONE raises the bar)
        effective_min_score = self.min_weighted_score
        if regime_state is not None and regime_state.min_score_override is not None:
            effective_min_score = max(
                self.min_weighted_score, regime_state.min_score_override
            )

        if weighted_score < effective_min_score:
            return Signal("PASS", 0.0, 0.0)

        # Store voter scores on the strategy instance so the engine can register
        # them with the actual slug after order creation.  DecisionSnapshot does
        # not carry slug, so we cannot call register_votes_for_slug here.
        if self.weight_manager is not None:
            self._last_voter_scores = {
                vname: (vscore, direction)
                for vname, vscore in all_voter_scores.items()
            }

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0
        edge = self._momentum_edge(abs(move_bps))
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        confidence = round(min(weighted_score, 1.0), 4)

        return Signal(
            direction, round(edge, 4), confidence,
            fill_mode="taker", estimated_accuracy=accuracy,
            regime_sizing_mult=regime_sizing,
        )


@dataclass
class CandleSniperMakerConfig(CandleSniperConfig):
    """CandleSniper but posts limit orders at $0.52 instead of taker crossing.

    The friend's approach: decide direction from indicators, post a limit
    order near $0.50 at the window open, get filled as the book populates.

    At $0.52 fill: breakeven WR = 52%. Our indicators hit 83%+ when 3 agree.
    At $0.70 taker fill: breakeven WR = 70%. That's why taker loses money.

    Uses fill_mode="maker" so the paper engine posts a limit order and waits
    for the market to come to us, instead of crossing the spread.
    """

    lane_model_name: str = "candle_sniper_maker"

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        sig = super().generate_signal(snap, bias_tracker)
        if sig.direction == "PASS":
            return sig
        # Override to maker fill — post limit order instead of taker
        return Signal(
            direction=sig.direction,
            edge=sig.edge,
            confidence=sig.confidence,
            fill_mode="maker",
            estimated_accuracy=sig.estimated_accuracy,
        )


def _maker_wrap(base_cls):
    """Helper: create a maker variant of any taker strategy."""
    # Returns a signal with fill_mode="maker" instead of "taker"
    original_generate = base_cls.generate_signal

    def _maker_generate(self, snap, bias_tracker=None):
        sig = original_generate(self, snap, bias_tracker)
        if sig.direction == "PASS":
            return sig
        return Signal(
            direction=sig.direction, edge=sig.edge,
            confidence=sig.confidence, fill_mode="maker",
            estimated_accuracy=sig.estimated_accuracy,
        )
    return _maker_generate


@dataclass
class Voting6MakerConfig(VotingConfig):
    """Voting >=6 as maker. 94% WR taker-breakeven = profitable at maker fills."""
    lane_model_name: str = "voting_6_maker"
    min_votes: int = 6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 30

    generate_signal = _maker_wrap(VotingConfig)


@dataclass
class StrongMomentumMakerConfig(StrongMomentumConfig):
    """Strong momentum (>=8bps) as maker. 78% WR vs 52% breakeven = +$0.26/trade."""
    lane_model_name: str = "strong_momentum_maker"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 30

    generate_signal = _maker_wrap(StrongMomentumConfig)


@dataclass
class Hour12MakerConfig(TimeOfDayConfig):
    """Hour 12 UTC as maker. $6.24/trade at 52% WR = already cheap fills."""
    lane_model_name: str = "hour_12_maker"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.duration_overrides and 5 in self.duration_overrides:
            self.duration_overrides[5]["entry_time_s"] = 30

    generate_signal = _maker_wrap(TimeOfDayConfig)


@dataclass
class HourlySniper1hConfig(CandleSniperConfig):
    """CandleSniper variant tuned for 1h Polymarket windows.

    Higher timeframe = options data more relevant, momentum less reliable.
    Entry at 720s (12min, 20% of window). Higher selectivity threshold.
    """

    lane_model_name: str = "hourly_sniper_1h"
    entry_time_s: int = 720         # 12 minutes into 1h window
    min_weighted_score: float = 0.60  # More selective than 5m (0.50)

    # Reduce momentum dominance for HTF
    w_momentum: float = 0.15         # Down from 0.30

    # Boost options-derived voters (more relevant for HTF)
    w_deribit_dvol: float = 0.04     # Up from 0.02
    w_deribit_skew: float = 0.04     # Up from 0.02
    w_ibit_gex: float = 0.05        # Up from 0.03
    w_term_structure: float = 0.06   # 2x default -- more relevant for HTF
    w_max_pain: float = 0.04         # 2x default
    w_skew_accel: float = 0.04       # 2x default

    # Boost cross-asset breadth (more relevant for HTF)
    w_cross_breadth: float = 0.05    # Up from 0.03
    w_fear_greed: float = 0.04      # Up from 0.02

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Only fire on 1h windows
        if snap.duration_minutes != 60:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker=bias_tracker)


@dataclass
class DailySniper1440Config(CandleSniperConfig):
    """CandleSniper variant tuned for daily Polymarket windows.

    Daily windows (1440m) are dominated by macro sentiment, options positioning,
    and max pain gravity — not short-term Binance momentum. Weights shift
    heavily toward options/sentiment voters and away from price-derived voters.
    """

    lane_model_name: str = "daily_sniper_1440"
    entry_time_s: int = 3600          # 1 hour into daily window
    min_weighted_score: float = 0.65  # Very selective for daily

    # Heavily reduce price-derived voters (less reliable over 24h)
    w_momentum: float = 0.08          # Down from 0.30 — momentum barely relevant
    w_vol_norm: float = 0.05          # Down from 0.14
    w_range: float = 0.03             # Down from 0.08

    # Max out options voters (most relevant for daily)
    w_deribit_dvol: float = 0.06      # 3x default
    w_deribit_skew: float = 0.06      # 3x default
    w_ibit_gex: float = 0.06          # 2x default — GEX is daily-scale
    w_term_structure: float = 0.08    # ~3x default — term structure is key for daily
    w_max_pain: float = 0.06          # 3x default — max pain gravity strongest for daily
    w_skew_accel: float = 0.04        # 2x default

    # Boost macro/sentiment voters
    w_cross_breadth: float = 0.06     # 2x default — macro breadth matters for daily
    w_fear_greed: float = 0.06        # 3x default — sentiment is daily-scale
    w_futures_basis: float = 0.05     # contango/backwardation matters more daily

    # Boost Polymarket flow (accumulates over hours)
    w_poly_flow: float = 0.05         # Up from 0.04
    w_poly_whale: float = 0.05        # Up from 0.03

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        # Only fire on daily windows
        if snap.duration_minutes != 1440:
            return Signal("PASS", 0.0, 0.0)
        return super().generate_signal(snap, bias_tracker=bias_tracker)


@dataclass
class ContrarianExtremeConfig(_SingleLaneStrategy):
    """Contrarian signal: BUY_NO when poly_mid >= 0.90 (market overprices UP).

    Data: When poly_mid >= 0.90, actual UP rate is only 58-66%.
    BUY_NO cost: ~$0.05-0.10. Breakeven WR: ~10%.
    Actual DOWN rate: ~42% → EV = $0.36/trade.
    SOL 68% DOWN, DOGE 67%, XRP 44%. Exclude ETH (0% DOWN at extremes).

    This is fully independent from momentum — it bets AGAINST the crowd
    when the market is too confident.
    """
    lane_model_name: str = "contrarian_extreme"
    min_poly_mid: float = 0.90
    asset_blocklist: tuple[str, ...] = ("eth",)  # ETH 0% DOWN rate at extremes

    def generate_signal(self, snap: DecisionSnapshot, bias_tracker=None) -> Signal:
        if snap.poly_mid_at_entry is None:
            return Signal("PASS", 0.0, 0.0)
        if snap.poly_mid_at_entry < self.min_poly_mid:
            return Signal("PASS", 0.0, 0.0)

        # Always BUY_NO at extremes (contrarian)
        # Edge = how far above 0.90 the mid is (more extreme = more overpriced)
        edge = round(snap.poly_mid_at_entry - 0.85, 4)
        # NO token cost = 1 - poly_mid (very cheap at extremes)
        no_cost = 1.0 - snap.poly_mid_at_entry
        # Accuracy: data shows ~42% DOWN rate at poly_mid >= 0.90
        # But breakeven is only ~10%, so even 42% is highly profitable
        accuracy = 0.42
        confidence = min((snap.poly_mid_at_entry - 0.85) / 0.15, 1.0)

        return Signal("BUY_NO", edge, confidence, estimated_accuracy=accuracy, fill_mode="taker")


__all__ = [
    "VolRegimeMomentumConfig",
    "VolSupertrendChallengerConfig",
    "DivergenceChallengerConfig",
    "BasisCompositeConfig",
    "BasisSolXrpConfig",
    "Basis15mConfig",
    "BasisNoBnbEthConfig",
    "MeanReversionConfig",
    "StrongMomentumConfig",
    "Sniper15mConfig",
    "HighConfidenceConfig",
    "ConfluenceConfig",
    "PolyConfirmationConfig",
    "FlowConfirmedConfig",
    "FlowConfirmedSolConfig",
    "FlowConfirmedBtcConfig",
    "FlowConfirmed2123UtcConfig",
    "SpreadCompressionConfig",
    "AdverseSelectionRegimeConfig",
    "TimeOfDayConfig",
    "VotingConfig",
    "CompositeFilterConfig",
    "CompositeVotingConfig",
    "BookConfirmedConfig",
    "CompositeBookConfig",
    "SweetSpotMidConfig",
    "SweetSpot60sConfig",
    "SweetSpot60sSolConfig",
    "SweetSpot15mConfig",
    "XrpBtc15mConfig",
    "FullStackConfig",
    "BuyNo15mConfig",
    "Hour12Config",
    "WinStreakConfig",
    "LateEntry5mConfig",
    "CandleSniperConfig",
    "CandleSniperMakerConfig",
    "Voting6MakerConfig",
    "StrongMomentumMakerConfig",
    "Hour12MakerConfig",
    "HourlySniper1hConfig",
]
