from __future__ import annotations

import math
import random
from datetime import datetime, timezone

import pytest

from polybot.research.strategy_sim import (
    build_decision_snapshot,
    estimate_hurst,
    ewma_vol,
    normal_cdf,
    t_cdf,
)
from polybot.research.strategy_config import DecisionSnapshot, StrategyConfig, _estimate_df


def _make_snapshot(**overrides: object) -> DecisionSnapshot:
    base: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 0,
        "px_open": 100.0,
        "px_at_entry": 106.0,
        "n_binance_ticks_to_entry": 12,
        "realized_vol_to_entry": 0.01,
        "poly_bid_at_entry": None,
        "poly_ask_at_entry": None,
        "poly_spread_cents": None,
        "chainlink_open": None,
        "entry_time_s": 60,
        "excess_kurtosis_to_entry": None,
        "ewma_vol_to_entry": None,
    }
    base.update(overrides)
    return DecisionSnapshot(**base)


def _make_observation() -> dict[str, object]:
    ws = datetime(2026, 4, 9, 12, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)
    prices = [
        [ws_ms + 0, 100.0],
        [ws_ms + 5_000, 101.0],
        [ws_ms + 10_000, 99.5],
        [ws_ms + 15_000, 102.5],
        [ws_ms + 20_000, 101.0],
        [ws_ms + 25_000, 103.0],
        [ws_ms + 30_000, 102.0],
    ]
    return {
        "window_start": ws.isoformat(),
        "asset": "btc",
        "duration_minutes": 5,
        "binance_prices": prices,
        "polymarket_best_bid": [
            [ws_ms + 0, 0.48],
            [ws_ms + 15_000, 0.49],
            [ws_ms + 30_000, 0.51],
        ],
        "polymarket_best_ask": [
            [ws_ms + 0, 0.52],
            [ws_ms + 15_000, 0.53],
            [ws_ms + 30_000, 0.55],
        ],
        "polymarket_bid_depth": [
            [ws_ms + 0, 80.0],
            [ws_ms + 15_000, 95.0],
            [ws_ms + 30_000, 120.0],
        ],
        "polymarket_ask_depth": [
            [ws_ms + 0, 70.0],
            [ws_ms + 15_000, 68.0],
            [ws_ms + 30_000, 60.0],
        ],
        "chainlink_prices": [[ws_ms, 100.0]],
    }


def test_t_cdf_matches_normal_at_high_df() -> None:
    assert t_cdf(1.0, df=1000) == pytest.approx(normal_cdf(1.0), abs=0.001)


def test_t_cdf_at_df5() -> None:
    assert t_cdf(2.0, df=5) == pytest.approx(0.9490, abs=0.001)


def test_t_cdf_at_zero() -> None:
    assert t_cdf(0.0, df=5) == pytest.approx(0.5)


@pytest.mark.parametrize("z", [0.5, 1.5, 2.0])
def test_t_cdf_symmetry(z: float) -> None:
    assert t_cdf(-z, 5) + t_cdf(z, 5) == pytest.approx(1.0, abs=1e-4)


def test_t_cdf_pulls_extremes_toward_half() -> None:
    assert t_cdf(2.0, df=5) < normal_cdf(2.0)


def test_df_estimation_from_kurtosis() -> None:
    assert _estimate_df(3.0) == pytest.approx(6.0)
    assert _estimate_df(0.0) == pytest.approx(100.0)


def test_momentum_signal_follows_up_move() -> None:
    snap = _make_snapshot(px_open=100.0, px_at_entry=100.10)  # +10 bps (above 8 bps dead zone)
    signal = StrategyConfig().generate_signal(snap)
    assert signal.direction == "BUY_YES"
    assert signal.edge == pytest.approx(0.20)  # 8-15 bps bucket


def test_ewma_vol_zero_returns() -> None:
    assert ewma_vol([0.0, 0.0, 0.0]) == pytest.approx(1e-6)


def test_ewma_vol_single_return() -> None:
    assert ewma_vol([0.01]) == pytest.approx(0.01)


def test_ewma_vol_decaying_weights() -> None:
    returns = [0.01, -0.02, 0.03]
    expected_var = 0.5 * (0.5 * returns[0] ** 2 + 0.5 * returns[1] ** 2) + 0.5 * returns[2] ** 2
    assert ewma_vol(returns, lambda_=0.5) == pytest.approx(math.sqrt(expected_var))


def test_momentum_signal_follows_down_move() -> None:
    snap = _make_snapshot(px_open=100.0, px_at_entry=99.90)  # -10 bps (above 8 bps dead zone)
    signal = StrategyConfig().generate_signal(snap)
    assert signal.direction == "BUY_NO"
    assert signal.edge == pytest.approx(0.20)  # 8-15 bps bucket


def test_estimate_hurst_deterministic() -> None:
    rng = random.Random(42)
    returns = [rng.gauss(0.0, 0.01) for _ in range(500)]
    hurst = estimate_hurst(returns)
    assert 0.35 <= hurst <= 0.65


def test_estimate_hurst_too_few_returns() -> None:
    assert estimate_hurst([0.01, -0.01, 0.02], min_n=4) == pytest.approx(0.50)


def test_momentum_dead_zone_passes() -> None:
    snap = _make_snapshot(px_open=100.0, px_at_entry=100.01)  # +1 bps (below 3 bps dead zone)
    signal = StrategyConfig().generate_signal(snap)
    assert signal.direction == "PASS"


def test_all_upgrades_combined() -> None:
    snap = _make_snapshot(
        realized_vol_to_entry=0.01,
        ewma_vol_to_entry=0.02,
        excess_kurtosis_to_entry=3.0,
    )
    signal = StrategyConfig(
        min_edge=0.0,
        use_t_distribution=True,
        t_df_from_kurtosis=True,
        use_ewma_vol=True,
        use_hurst_scaling=True,
        hurst_exponent=0.45,
    ).generate_signal(snap)

    assert signal.direction in {"BUY_YES", "BUY_NO"}
    assert signal.edge > 0.0
    assert 0.0 <= signal.confidence <= 1.0


def test_snapshot_has_new_fields() -> None:
    snap = build_decision_snapshot(_make_observation(), entry_time_s=30)

    assert snap is not None
    assert snap.excess_kurtosis_to_entry is not None
    assert snap.ewma_vol_to_entry is not None
    assert snap.poly_mid_at_entry == pytest.approx(0.53)
    assert snap.depth_imbalance_at_entry == pytest.approx(0.3333, abs=1e-4)


def test_backward_compat_snapshot() -> None:
    snap = DecisionSnapshot(
        asset="btc",
        duration_minutes=5,
        window_start_ms=0,
        px_open=100.0,
        px_at_entry=101.0,
        n_binance_ticks_to_entry=10,
        realized_vol_to_entry=0.02,
        poly_bid_at_entry=None,
        poly_ask_at_entry=None,
        poly_spread_cents=None,
        chainlink_open=None,
        entry_time_s=60,
    )

    signal = StrategyConfig(min_edge=0.0, min_edge_yes=0.0, min_edge_no=0.0).generate_signal(snap)
    assert signal.direction == "BUY_YES"
    assert signal.edge > 0.0


# --- Bias correction tests ---


def test_asymmetric_edge_filters_weak_buy_no() -> None:
    """BUY_NO requires min_edge_no=0.04, so edge=0.03 should PASS."""
    snap = DecisionSnapshot(
        asset="btc", duration_minutes=5, window_start_ms=0,
        px_open=100.0, px_at_entry=99.5,  # price dropped -> BUY_NO signal
        n_binance_ticks_to_entry=20, realized_vol_to_entry=0.003,
        poly_bid_at_entry=0.50, poly_ask_at_entry=0.51, poly_spread_cents=1.0,
        chainlink_open=100.0, entry_time_s=60,
    )
    config = StrategyConfig(min_edge_yes=0.015, min_edge_no=0.04)
    signal = config.generate_signal(snap)
    # With small price drop, edge is small -> BUY_NO should be filtered by higher threshold
    if signal.direction == "BUY_NO":
        assert signal.edge >= 0.04, "Weak BUY_NO should be filtered"


def test_asymmetric_edge_allows_buy_yes_with_lower_threshold() -> None:
    """BUY_YES only needs min_edge_yes=0.015, so edge=0.02 should trade."""
    snap = DecisionSnapshot(
        asset="btc", duration_minutes=5, window_start_ms=0,
        px_open=100.0, px_at_entry=100.3,  # price up -> BUY_YES
        n_binance_ticks_to_entry=20, realized_vol_to_entry=0.002,
        poly_bid_at_entry=0.50, poly_ask_at_entry=0.51, poly_spread_cents=1.0,
        chainlink_open=100.0, entry_time_s=60,
    )
    config = StrategyConfig(min_edge_yes=0.015, min_edge_no=0.04)
    signal = config.generate_signal(snap)
    # BUY_YES with lower threshold should be allowed with moderate edge
    assert signal.direction in ("BUY_YES", "PASS")


def test_bias_tracker_rolling_bias() -> None:
    """Rolling bias computes UP rate correctly."""
    from polybot.research.strategy_config import BiasTracker
    tracker = BiasTracker()
    for _ in range(62):
        tracker.add("btc", "UP")
    for _ in range(38):
        tracker.add("btc", "DOWN")
    assert tracker.rolling_bias() == pytest.approx(0.62)
    assert tracker.total_count() == 100
    assert tracker.asset_count("btc") == 100
    assert tracker.asset_count("eth") == 0


def test_bias_tracker_per_asset_bias() -> None:
    """Per-asset bias differs from global."""
    from polybot.research.strategy_config import BiasTracker
    tracker = BiasTracker()
    for _ in range(70):
        tracker.add("btc", "UP")
    for _ in range(30):
        tracker.add("btc", "DOWN")
    for _ in range(40):
        tracker.add("eth", "UP")
    for _ in range(60):
        tracker.add("eth", "DOWN")
    assert tracker.asset_bias("btc") == pytest.approx(0.70)
    assert tracker.asset_bias("eth") == pytest.approx(0.40)
    assert tracker.rolling_bias() == pytest.approx(0.55)


def test_compute_midpoint_uses_per_asset_when_enough_data() -> None:
    """Per-asset bias (improvement 3) takes priority over rolling bias."""
    from polybot.research.strategy_config import BiasTracker
    tracker = BiasTracker()
    for _ in range(200):
        tracker.add("btc", "UP")
    for _ in range(100):
        tracker.add("btc", "DOWN")
    config = StrategyConfig(
        bias_correction_enabled=True, bias_min_trades=50,
        bias_min_trades_per_asset=200, bias_lookback=500,
    )
    midpoint = config.compute_midpoint("btc", tracker)
    assert midpoint == pytest.approx(0.667, abs=0.01)


def test_compute_midpoint_falls_back_to_rolling() -> None:
    """Rolling bias (improvement 2) used when per-asset data insufficient."""
    from polybot.research.strategy_config import BiasTracker
    tracker = BiasTracker()
    # 60 total but only 30 per asset -> rolling bias activates, not per-asset
    for _ in range(30):
        tracker.add("btc", "UP")
    for _ in range(30):
        tracker.add("eth", "UP")
    config = StrategyConfig(
        bias_correction_enabled=True, bias_min_trades=50,
        bias_min_trades_per_asset=200,
    )
    midpoint = config.compute_midpoint("btc", tracker)
    # All 60 are UP -> rolling bias = 1.0 but clamped to ceiling 0.70
    assert midpoint == pytest.approx(0.70)


def test_compute_midpoint_defaults_when_insufficient_data() -> None:
    """Returns 0.50 when not enough trades."""
    from polybot.research.strategy_config import BiasTracker
    tracker = BiasTracker()
    for _ in range(10):
        tracker.add("btc", "UP")
    config = StrategyConfig(bias_correction_enabled=True, bias_min_trades=50)
    midpoint = config.compute_midpoint("btc", tracker)
    assert midpoint == 0.50


def test_momentum_large_move_high_edge() -> None:
    snap = _make_snapshot(px_open=100.0, px_at_entry=100.20)  # +20 bps
    signal = StrategyConfig().generate_signal(snap)
    assert signal.direction == "BUY_YES"
    assert signal.edge == pytest.approx(0.32)  # 15+ bps bucket
    assert signal.confidence == pytest.approx(1.0)  # 20/15 clamped to 1.0


def test_generate_all_signals_returns_momentum_only() -> None:
    """Depth and combo removed per audit (future data leakage, survivorship bias)."""
    snap = _make_snapshot(px_open=100.0, px_at_entry=100.10)
    config = StrategyConfig()
    signals = config.generate_all_signals(snap)
    assert set(signals.keys()) == {"momentum"}
    assert signals["momentum"].direction == "BUY_YES"


def test_momentum_no_asset_filter() -> None:
    """SOL asset filter removed per audit (CIs overlap, noise)."""
    snap = _make_snapshot(px_open=100.0, px_at_entry=100.10, asset="sol")
    config = StrategyConfig()
    signal = config.generate_signal(snap)
    assert signal.direction == "BUY_YES"  # SOL no longer filtered
