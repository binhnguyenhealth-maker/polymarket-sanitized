"""Tests for SignalConsolidator — single best signal per window."""
from __future__ import annotations

import pytest

from polybot.research.signal_consolidator import (
    ConsolidationResult,
    SignalConsolidator,
)
from polybot.research.strategy_config import Signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MockStrategy:
    """Strategy that returns a fixed signal."""

    def __init__(self, signal: Signal) -> None:
        self._signal = signal

    def generate_signal(self, snap, bias_tracker=None) -> Signal:
        return self._signal


class ExplodingStrategy:
    """Strategy that always raises."""

    def generate_signal(self, snap, bias_tracker=None):
        raise RuntimeError("boom")


DUMMY_SNAP = object()  # DecisionSnapshot placeholder — consolidator only forwards it


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSignalConsolidatorEmpty:
    """No strategies or all-PASS edge cases."""

    def test_no_strategies_returns_none(self):
        sc = SignalConsolidator()
        assert sc.select_best(DUMMY_SNAP) is None

    def test_all_pass_returns_none(self):
        pass_signal = Signal("PASS", 0.0, 0.0)
        sc = SignalConsolidator([
            ("lane_a", MockStrategy(pass_signal)),
            ("lane_b", MockStrategy(pass_signal)),
        ])
        result = sc.select_best(DUMMY_SNAP)
        assert result is None

    def test_strategy_count_empty(self):
        sc = SignalConsolidator()
        assert sc.strategy_count == 0


class TestSignalConsolidatorSingleCandidate:
    """One non-PASS strategy fires."""

    def test_single_candidate_selected(self):
        sig = Signal("BUY_YES", 0.05, 0.8, estimated_accuracy=0.70)
        sc = SignalConsolidator([("lane_a", MockStrategy(sig))])

        result = sc.select_best(DUMMY_SNAP)

        assert result is not None
        assert result.selected_lane == "lane_a"
        assert result.selected_signal is sig
        assert result.candidates_count == 1

    def test_single_candidate_among_passes(self):
        pass_sig = Signal("PASS", 0.0, 0.0)
        buy_sig = Signal("BUY_NO", 0.03, 0.6, estimated_accuracy=0.65)

        sc = SignalConsolidator([
            ("pass_1", MockStrategy(pass_sig)),
            ("buyer", MockStrategy(buy_sig)),
            ("pass_2", MockStrategy(pass_sig)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result is not None
        assert result.selected_lane == "buyer"
        assert result.candidates_count == 1


class TestSignalConsolidatorMultipleCandidates:
    """Multiple non-PASS strategies — EV ranking."""

    def test_picks_highest_ev(self):
        # EV = accuracy * confidence * regime_mult
        # low:  0.60 * 0.5 * 1.0 = 0.30
        # mid:  0.70 * 0.7 * 1.0 = 0.49
        # high: 0.80 * 0.9 * 1.0 = 0.72
        low = Signal("BUY_YES", 0.02, 0.5, estimated_accuracy=0.60)
        mid = Signal("BUY_NO", 0.04, 0.7, estimated_accuracy=0.70)
        high = Signal("BUY_YES", 0.06, 0.9, estimated_accuracy=0.80)

        sc = SignalConsolidator([
            ("low_lane", MockStrategy(low)),
            ("mid_lane", MockStrategy(mid)),
            ("high_lane", MockStrategy(high)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result is not None
        assert result.selected_lane == "high_lane"
        assert result.selected_signal is high
        assert result.candidates_count == 3

    def test_regime_mult_affects_ranking(self):
        # Without regime: both EV = 0.70 * 0.8 = 0.56
        # With regime 0.5: EV = 0.70 * 0.8 * 0.5 = 0.28
        full_regime = Signal("BUY_YES", 0.05, 0.8, estimated_accuracy=0.70, regime_sizing_mult=1.0)
        half_regime = Signal("BUY_NO", 0.05, 0.8, estimated_accuracy=0.70, regime_sizing_mult=0.5)

        sc = SignalConsolidator([
            ("half", MockStrategy(half_regime)),
            ("full", MockStrategy(full_regime)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result.selected_lane == "full"

    def test_default_accuracy_when_none(self):
        # estimated_accuracy=None -> defaults to 0.60
        # EV = 0.60 * 0.9 * 1.0 = 0.54
        no_acc = Signal("BUY_YES", 0.05, 0.9, estimated_accuracy=None)
        # EV = 0.70 * 0.7 * 1.0 = 0.49
        with_acc = Signal("BUY_NO", 0.05, 0.7, estimated_accuracy=0.70)

        sc = SignalConsolidator([
            ("no_acc", MockStrategy(no_acc)),
            ("with_acc", MockStrategy(with_acc)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result.selected_lane == "no_acc"  # 0.54 > 0.49


class TestSignalConsolidatorTiebreaker:
    """Same EV — tiebreaker by confidence."""

    def test_same_ev_picks_higher_confidence(self):
        # Both EV = 0.60 * 0.6 * 1.0 = 0.36
        # But sig_a has confidence 0.6, sig_b has confidence 0.72
        sig_a = Signal("BUY_YES", 0.05, 0.6, estimated_accuracy=0.60)
        # EV = 0.50 * 0.72 * 1.0 = 0.36  (same EV)
        sig_b = Signal("BUY_NO", 0.05, 0.72, estimated_accuracy=0.50)

        sc = SignalConsolidator([
            ("lane_a", MockStrategy(sig_a)),
            ("lane_b", MockStrategy(sig_b)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result.selected_lane == "lane_b"  # higher confidence wins tie


class TestSignalConsolidatorExceptionSafety:
    """Strategies that raise are skipped."""

    def test_exception_skipped_others_evaluated(self):
        good_sig = Signal("BUY_YES", 0.05, 0.8, estimated_accuracy=0.70)

        sc = SignalConsolidator([
            ("exploder", ExplodingStrategy()),
            ("good", MockStrategy(good_sig)),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result is not None
        assert result.selected_lane == "good"
        assert result.candidates_count == 1

    def test_all_explode_returns_none(self):
        sc = SignalConsolidator([
            ("boom1", ExplodingStrategy()),
            ("boom2", ExplodingStrategy()),
        ])
        assert sc.select_best(DUMMY_SNAP) is None


class TestConsolidationResultSerialization:
    """to_dict() output."""

    def test_to_dict_structure(self):
        sig = Signal("BUY_YES", 0.05, 0.8, estimated_accuracy=0.70)
        result = ConsolidationResult(
            selected_signal=sig,
            selected_lane="lane_a",
            candidates_count=2,
            all_candidates=(
                ("lane_a", 0.56, sig),
                ("lane_b", 0.42, sig),
            ),
        )

        d = result.to_dict()
        assert d["selected_lane"] == "lane_a"
        assert d["candidates_count"] == 2
        assert len(d["candidates"]) == 2
        assert d["candidates"][0] == ("lane_a", 0.56)
        assert d["candidates"][1] == ("lane_b", 0.42)

    def test_to_dict_rounds_scores(self):
        sig = Signal("BUY_NO", 0.03, 0.7)
        result = ConsolidationResult(
            selected_signal=sig,
            selected_lane="x",
            candidates_count=1,
            all_candidates=(("x", 0.123456789, sig),),
        )
        d = result.to_dict()
        assert d["candidates"][0][1] == 0.1235  # rounded to 4 decimals


class TestSignalConsolidatorRegister:
    """register() method adds strategies."""

    def test_register_adds_strategy(self):
        sc = SignalConsolidator()
        assert sc.strategy_count == 0

        sig = Signal("BUY_YES", 0.05, 0.8)
        sc.register("new_lane", MockStrategy(sig))

        assert sc.strategy_count == 1
        result = sc.select_best(DUMMY_SNAP)
        assert result is not None
        assert result.selected_lane == "new_lane"

    def test_register_multiple(self):
        sc = SignalConsolidator()
        for i in range(5):
            sc.register(f"lane_{i}", MockStrategy(Signal("PASS", 0.0, 0.0)))
        assert sc.strategy_count == 5


class TestSignalConsolidatorCandidatesCount:
    """candidates_count reflects non-PASS signals only."""

    def test_counts_only_non_pass(self):
        pass_sig = Signal("PASS", 0.0, 0.0)
        buy_sig = Signal("BUY_YES", 0.05, 0.8, estimated_accuracy=0.70)
        sell_sig = Signal("BUY_NO", 0.03, 0.6, estimated_accuracy=0.65)

        sc = SignalConsolidator([
            ("pass_1", MockStrategy(pass_sig)),
            ("buyer", MockStrategy(buy_sig)),
            ("pass_2", MockStrategy(pass_sig)),
            ("seller", MockStrategy(sell_sig)),
            ("exploder", ExplodingStrategy()),
        ])

        result = sc.select_best(DUMMY_SNAP)
        assert result is not None
        assert result.candidates_count == 2  # buyer + seller, not pass or exploder
