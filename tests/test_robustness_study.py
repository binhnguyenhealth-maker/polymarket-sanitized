"""Tests for the robustness study components."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add scripts dir to path for importing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from robustness_study import (
    BootstrapCI,
    RegimeStats,
    SweepResult,
    Tick,
    TradeResult,
    bootstrap_confidence_intervals,
    compute_autocorrelation,
    compute_metrics,
    compute_total_cost,
    dynamic_taker_fee_rate,
    equity_curve_analysis,
    simulate_trades,
    streak_analysis,
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------
def _make_tick(
    yes_price: float,
    market_id: str = "test_market",
    best_bid: float = 0.49,
    best_ask: float = 0.51,
    spread: float = 0.02,
    timestamp: str = "2026-03-14T22:00:00+00:00",
) -> Tick:
    return Tick(
        timestamp=timestamp,
        market_id=market_id,
        yes_price=yes_price,
        best_bid=best_bid,
        best_ask=best_ask,
        spread=spread,
        volume_24h=10000.0,
        action="hold",
        confidence=0.0,
        expected_edge=0.0,
    )


def _make_spike_ticks(
    base_price: float = 0.50,
    spike_amount: float = 0.10,
    n_flat: int = 15,
    n_revert: int = 15,
    market_id: str = "test_market",
) -> list[Tick]:
    """Create a tick series with a spike that reverts.

    Pattern: flat -> spike up -> revert back to base
    """
    ticks: list[Tick] = []
    # Flat period (lookback buffer)
    for i in range(n_flat):
        ts = f"2026-03-14T22:00:{i:02d}+00:00"
        ticks.append(_make_tick(base_price, market_id=market_id, timestamp=ts))

    # Spike at the boundary
    spike_price = base_price + spike_amount
    ts_spike = f"2026-03-14T22:00:{n_flat:02d}+00:00"
    ticks.append(_make_tick(spike_price, market_id=market_id, timestamp=ts_spike))

    # Revert period
    for i in range(n_revert):
        revert_price = spike_price - (spike_amount * (i + 1) / n_revert)
        ts = f"2026-03-14T22:01:{i:02d}+00:00"
        ticks.append(_make_tick(revert_price, market_id=market_id, timestamp=ts))

    return ticks


def _make_trade_result(pnl: float, timestamp: str = "2026-03-14T22:00:00+00:00") -> TradeResult:
    return TradeResult(
        tick_index=0,
        timestamp=timestamp,
        market_id="test",
        action="buy_no",
        entry_price=0.50,
        horizon_price=0.45,
        move=0.10,
        raw_pnl=pnl + 0.01,
        total_cost=0.01,
        net_pnl=pnl,
        confidence=0.5,
        spread=0.02,
    )


# ---------------------------------------------------------------------------
# Cost model tests
# ---------------------------------------------------------------------------
class TestCostModel:
    def test_fee_at_midpoint(self) -> None:
        """Fee is highest at p=0.50."""
        fee_50 = dynamic_taker_fee_rate(0.50)
        fee_30 = dynamic_taker_fee_rate(0.30)
        assert fee_50 > fee_30

    def test_fee_symmetric(self) -> None:
        """Fee is symmetric around 0.50."""
        assert abs(dynamic_taker_fee_rate(0.30) - dynamic_taker_fee_rate(0.70)) < 1e-10

    def test_fee_at_extremes(self) -> None:
        """Fee is very small at extreme prices."""
        fee_05 = dynamic_taker_fee_rate(0.05)
        fee_50 = dynamic_taker_fee_rate(0.50)
        assert fee_05 < fee_50 / 10

    def test_total_cost_positive(self) -> None:
        """Total cost is always positive."""
        cost = compute_total_cost(0.50, 0.02)
        assert cost > 0


# ---------------------------------------------------------------------------
# Strategy simulation tests
# ---------------------------------------------------------------------------
class TestSimulateTrades:
    def test_no_signals_on_flat_ticks(self) -> None:
        """No signals when price doesn't move."""
        ticks = [_make_tick(0.50, timestamp=f"2026-03-14T22:00:{i:02d}+00:00") for i in range(30)]
        trades = simulate_trades(ticks, lookback=12, threshold=0.08)
        assert len(trades) == 0

    def test_spike_generates_signal(self) -> None:
        """A price spike exceeding threshold generates trade signals."""
        ticks = _make_spike_ticks(base_price=0.50, spike_amount=0.10)
        trades = simulate_trades(ticks, lookback=12, threshold=0.08)
        assert len(trades) > 0
        # Spike was upward, so strategy should fade with buy_no
        assert trades[0].action == "buy_no"

    def test_small_move_no_signal(self) -> None:
        """Move below threshold generates no signals."""
        ticks = _make_spike_ticks(base_price=0.50, spike_amount=0.05)
        trades = simulate_trades(ticks, lookback=12, threshold=0.08)
        assert len(trades) == 0

    def test_lookback_respected(self) -> None:
        """No signals generated in the first `lookback` ticks."""
        ticks = _make_spike_ticks(base_price=0.50, spike_amount=0.15)
        trades = simulate_trades(ticks, lookback=12, threshold=0.08)
        for t in trades:
            assert t.tick_index >= 12


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------
class TestComputeMetrics:
    def test_empty_trades(self) -> None:
        m = compute_metrics([])
        assert m["count"] == 0
        assert m["win_rate"] == 0.0

    def test_all_wins(self) -> None:
        trades = [_make_trade_result(0.10) for _ in range(10)]
        m = compute_metrics(trades)
        assert m["count"] == 10
        assert m["win_rate"] == 1.0
        assert m["total_pnl"] > 0
        assert m["max_drawdown"] == 0.0

    def test_all_losses(self) -> None:
        trades = [_make_trade_result(-0.10) for _ in range(10)]
        m = compute_metrics(trades)
        assert m["win_rate"] == 0.0
        assert m["total_pnl"] < 0
        assert m["max_drawdown"] > 0

    def test_mixed_trades(self) -> None:
        trades = [
            _make_trade_result(0.20),
            _make_trade_result(-0.05),
            _make_trade_result(0.15),
            _make_trade_result(-0.10),
        ]
        m = compute_metrics(trades)
        assert m["count"] == 4
        assert m["win_rate"] == 0.5
        assert m["profit_factor"] > 1.0  # more wins than losses in absolute terms


# ---------------------------------------------------------------------------
# Bootstrap CI tests
# ---------------------------------------------------------------------------
class TestBootstrapCI:
    def test_positive_trades(self) -> None:
        """All-positive trades should give positive CI."""
        trades = [_make_trade_result(0.10) for _ in range(50)]
        ci = bootstrap_confidence_intervals(trades, n_iterations=1000, seed=42)
        assert ci.mean_pnl > 0
        assert ci.ci_lower_5 > 0
        assert ci.p_positive == 1.0

    def test_negative_trades(self) -> None:
        """All-negative trades should give negative CI."""
        trades = [_make_trade_result(-0.10) for _ in range(50)]
        ci = bootstrap_confidence_intervals(trades, n_iterations=1000, seed=42)
        assert ci.mean_pnl < 0
        assert ci.ci_upper_95 < 0
        assert ci.p_positive == 0.0

    def test_empty_trades(self) -> None:
        ci = bootstrap_confidence_intervals([], n_iterations=100)
        assert ci.mean_pnl == 0

    def test_ci_contains_mean(self) -> None:
        """Confidence interval should contain the actual mean."""
        trades = [_make_trade_result(0.05 + 0.01 * (i % 5)) for i in range(100)]
        ci = bootstrap_confidence_intervals(trades, n_iterations=1000, seed=42)
        assert ci.ci_lower_1 <= ci.mean_pnl <= ci.ci_upper_99


# ---------------------------------------------------------------------------
# Autocorrelation tests
# ---------------------------------------------------------------------------
class TestAutocorrelation:
    def test_independent_returns(self) -> None:
        """Independent trades should have near-zero autocorrelation."""
        import random
        rng = random.Random(42)
        trades = [_make_trade_result(rng.gauss(0, 0.1)) for _ in range(500)]
        ac = compute_autocorrelation(trades, max_lag=5)
        for lag, val in ac.items():
            assert abs(val) < 0.15  # should be near zero for independent

    def test_empty_trades(self) -> None:
        ac = compute_autocorrelation([], max_lag=5)
        assert ac == {}

    def test_few_trades(self) -> None:
        trades = [_make_trade_result(0.1), _make_trade_result(0.2)]
        ac = compute_autocorrelation(trades, max_lag=5)
        # Should handle gracefully with few trades
        assert isinstance(ac, dict)


# ---------------------------------------------------------------------------
# Streak analysis tests
# ---------------------------------------------------------------------------
class TestStreakAnalysis:
    def test_all_wins(self) -> None:
        trades = [_make_trade_result(0.10) for _ in range(10)]
        s = streak_analysis(trades)
        assert s["max_win_streak"] == 10
        assert s["max_loss_streak"] == 0

    def test_alternating(self) -> None:
        trades = []
        for i in range(10):
            pnl = 0.10 if i % 2 == 0 else -0.05
            trades.append(_make_trade_result(pnl))
        s = streak_analysis(trades)
        assert s["max_win_streak"] == 1
        assert s["max_loss_streak"] == 1

    def test_empty(self) -> None:
        s = streak_analysis([])
        assert s["max_win_streak"] == 0


# ---------------------------------------------------------------------------
# Equity curve tests
# ---------------------------------------------------------------------------
class TestEquityCurve:
    def test_monotonic_gains(self) -> None:
        trades = [_make_trade_result(0.10) for _ in range(10)]
        eq = equity_curve_analysis(trades)
        assert eq["final_equity"] == 1.0
        assert eq["max_drawdown"] == 0.0
        assert eq["underwater_pct"] == 0.0

    def test_single_loss(self) -> None:
        trades = [
            _make_trade_result(1.0),
            _make_trade_result(-0.5),
            _make_trade_result(1.0),
        ]
        eq = equity_curve_analysis(trades)
        assert eq["final_equity"] == 1.5
        assert eq["max_drawdown"] == 0.5

    def test_empty(self) -> None:
        eq = equity_curve_analysis([])
        assert eq["final_equity"] == 0
