"""Signal Consolidator — picks the single best signal per window.

Eliminates correlated bet amplification (3.2x avg bets/window) by
evaluating all strategy candidates and selecting the one with the
highest expected value.

Scoring: EV = confidence * estimated_accuracy * regime_sizing_mult
Ties broken by: highest confidence, then first in list order.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConsolidationResult:
    """Output of signal consolidation."""

    selected_signal: object  # Signal from strategy_config
    selected_lane: str  # Lane name that won
    candidates_count: int  # How many non-PASS signals competed
    all_candidates: tuple  # (lane_name, ev_score, signal) for all candidates

    def to_dict(self) -> dict:
        return {
            "selected_lane": self.selected_lane,
            "candidates_count": self.candidates_count,
            "candidates": [
                (name, round(score, 4)) for name, score, _ in self.all_candidates
            ],
        }


class SignalConsolidator:
    """Evaluates multiple strategy configs and picks the single best signal per window.

    Scoring: EV = confidence * estimated_accuracy * regime_sizing_mult
    Ties broken by: highest confidence, then first in list order.

    This eliminates the 3.2x correlated loss amplification on losing windows
    while preserving winning-window PnL (same direction, 1 bet instead of 3.2).
    """

    def __init__(
        self, strategies: list[tuple[str, object]] | None = None
    ) -> None:
        """
        Args:
            strategies: List of (lane_id, strategy_config) pairs to evaluate.
        """
        self._strategies: list[tuple[str, object]] = list(strategies) if strategies else []

    def register(self, lane_id: str, strategy: object) -> None:
        """Register a strategy for consolidation."""
        self._strategies.append((lane_id, strategy))

    def select_best(
        self, snap: object, bias_tracker: object = None
    ) -> ConsolidationResult | None:
        """Evaluate all registered strategies, return the single best signal.

        Args:
            snap: DecisionSnapshot
            bias_tracker: Optional BiasTracker for midpoint computation

        Returns:
            ConsolidationResult with the best signal, or None if all strategies PASS.
        """
        from polybot.research.strategy_config import Signal  # noqa: F811

        candidates: list[tuple[str, float, Signal]] = []

        for lane_id, strategy in self._strategies:
            try:
                signal = strategy.generate_signal(snap, bias_tracker=bias_tracker)
            except Exception:
                continue

            if signal.direction == "PASS":
                continue

            # Score by expected value: accuracy * confidence * regime adjustment
            accuracy = getattr(signal, "estimated_accuracy", None) or 0.60
            regime_mult = getattr(signal, "regime_sizing_mult", 1.0)
            confidence = signal.confidence

            ev_score = accuracy * confidence * regime_mult

            candidates.append((lane_id, ev_score, signal))

        if not candidates:
            return None

        # Sort by EV score descending, then by confidence as tiebreaker
        candidates.sort(key=lambda x: (x[1], x[2].confidence), reverse=True)

        best_lane, _best_score, best_signal = candidates[0]

        return ConsolidationResult(
            selected_signal=best_signal,
            selected_lane=best_lane,
            candidates_count=len(candidates),
            all_candidates=tuple(candidates),
        )

    @property
    def strategy_count(self) -> int:
        return len(self._strategies)
