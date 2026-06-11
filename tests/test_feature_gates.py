"""Tests for BasisCompositeConfig — feature gates, basis signal, orderflow, composite."""
from __future__ import annotations

import pytest

from polybot.research.challenger_strategies import BasisCompositeConfig
from polybot.research.strategy_config import DecisionSnapshot


def _snapshot(**overrides: object) -> DecisionSnapshot:
    base: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 0,
        "px_open": 100.0,
        "px_at_entry": 100.2,
        "n_binance_ticks_to_entry": 40,
        "realized_vol_to_entry": 0.002,
        "poly_bid_at_entry": 0.48,
        "poly_ask_at_entry": 0.52,
        "poly_spread_cents": 2.0,
        "chainlink_open": None,
        "entry_time_s": 120,
        "excess_kurtosis_to_entry": None,
        "ewma_vol_to_entry": 0.0018,
        "poly_mid_at_entry": 0.50,
        "bid_depth_at_entry": 150.0,
        "ask_depth_at_entry": 140.0,
        "depth_imbalance_at_entry": 0.034,
        "px_high_to_entry": 100.2,
        "px_low_to_entry": 99.9,
        "px_range_bps_to_entry": 30.0,
        "range_position_at_entry": 1.0,
        "rsi_at_entry": 75.0,
        "rsi_at_midpoint": 82.0,
        "taker_buy_vol": None,
        "taker_sell_vol": None,
    }
    base.update(overrides)
    return DecisionSnapshot(**base)


# ── Feature gates ──────────────────────────────────────────────────────

def test_gate_kurtosis_too_high_passes() -> None:
    """Kurtosis > 7.0 → PASS (fat tails, unreliable signal)."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(excess_kurtosis_to_entry=8.0),
    )
    assert signal.direction == "PASS"


def test_gate_kurtosis_moderate_trades() -> None:
    """Kurtosis 0-5 → should still trade if other conditions met."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(excess_kurtosis_to_entry=2.0, px_at_entry=100.2),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO")


def test_gate_kurtosis_none_passes_through() -> None:
    """None kurtosis → trades (field is optional)."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(excess_kurtosis_to_entry=None, px_at_entry=100.2),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO")


def test_gate_spread_too_tight_passes() -> None:
    """Spread < 2c → PASS (adversely selected per empirical data)."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(poly_spread_cents=1.5),
    )
    assert signal.direction == "PASS"


def test_gate_spread_too_wide_passes() -> None:
    """Spread > 10c (gate_max_spread_c) → PASS."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(poly_spread_cents=12.0),
    )
    assert signal.direction == "PASS"


def test_gate_spread_sweet_spot_trades() -> None:
    """Spread 2-10c → should trade."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(poly_spread_cents=5.0, px_at_entry=100.2),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO")


def test_gate_sol_requires_higher_edge() -> None:
    """SOL with 4bps move → edge=0.17 < gate_sol_min_edge=0.20 → PASS."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(asset="sol", px_at_entry=100.04),
    )
    assert signal.direction == "PASS"


def test_gate_sol_mid_move_trades() -> None:
    """SOL with 10bps move → edge=0.30 >= gate_sol_min_edge=0.20 → trades."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(asset="sol", px_at_entry=100.10),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO")


def test_gate_sol_large_move_trades() -> None:
    """SOL with 10bps move → trades."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(asset="sol", px_at_entry=100.10),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO")


def test_gate_momentum_dead_zone() -> None:
    """Move < 3bps (momentum_dead_zone_bps) → PASS."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(px_at_entry=100.002),
    )
    assert signal.direction == "PASS"


def test_gate_wide_market_spread_passes() -> None:
    """Spread > 5c (max_market_spread_c inherited from StrategyConfig) → PASS."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(poly_spread_cents=25.0),
    )
    assert signal.direction == "PASS"


# ── Basis signal ───────────────────────────────────────────────────────

def test_basis_positive_when_poly_lags() -> None:
    """poly_mid=0.50 with +10bps Binance move → Polymarket lags → BUY_YES."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            poly_mid_at_entry=0.50,
            poly_spread_cents=4.0,
        ),
    )
    assert signal.direction == "BUY_YES"


def test_basis_negative_when_poly_leads() -> None:
    """poly_mid=0.85 with +10bps move → Polymarket already overshot → PASS.

    implied_prob = 0.50 + 0.30 = 0.80 (edge=0.30 for 8-15bps)
    basis = 0.80 - 0.85 = -0.05 < -0.02 → PASS
    """
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            poly_mid_at_entry=0.85,
            poly_spread_cents=4.0,
        ),
    )
    assert signal.direction == "PASS"


def test_basis_negative_buy_no_when_poly_leads() -> None:
    """BUY_NO: -10bps move but poly_mid=0.15 → Polymarket already dropped → PASS.

    implied_prob = 0.50 - 0.30 = 0.20 (edge=0.30 for 8-15bps)
    basis = poly_mid - implied = 0.15 - 0.20 = -0.05 < -0.02 → PASS
    """
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=99.90,  # -10 bps
            poly_mid_at_entry=0.15,  # already dropped well below implied
            poly_spread_cents=4.0,
        ),
    )
    assert signal.direction == "PASS"


def test_basis_with_no_poly_mid_falls_back() -> None:
    """poly_mid=None → should not crash, still produce signal from momentum."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.2,
            poly_mid_at_entry=None,
            poly_spread_cents=4.0,
        ),
    )
    # Should not crash; direction depends on composite score
    assert signal.direction in ("BUY_YES", "BUY_NO", "PASS")


# ── Orderflow ──────────────────────────────────────────────────────────

def test_orderflow_confirms_buy() -> None:
    """Buy-dominated flow + positive momentum → BUY_YES."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.2,
            taker_buy_vol=2000.0,
            taker_sell_vol=500.0,
            poly_mid_at_entry=0.50,
        ),
    )
    assert signal.direction == "BUY_YES"


def test_orderflow_contradicts_momentum() -> None:
    """Sell-dominated flow + positive momentum → may PASS or BUY_YES (reduced score)."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.2,
            taker_buy_vol=200.0,
            taker_sell_vol=2000.0,
            poly_mid_at_entry=0.50,
        ),
    )
    # Contradicting flow reduces composite; direction depends on remaining score
    assert signal.direction in ("BUY_YES", "PASS")


def test_orderflow_zero_volume_no_crash() -> None:
    """Both volumes = 0 → no crash, flow_score stays 0."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.2,
            taker_buy_vol=0.0,
            taker_sell_vol=0.0,
        ),
    )
    assert signal.direction in ("BUY_YES", "BUY_NO", "PASS")


# ── Composite ─────────────────────────────────────────────────────────

def test_strong_signal_produces_buy_yes() -> None:
    """+20bps, poly_mid=0.50, buy flow → BUY_YES with edge >= 0.07."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.20,
            poly_mid_at_entry=0.50,
            taker_buy_vol=2000.0,
            taker_sell_vol=500.0,
            poly_spread_cents=4.0,
        ),
    )
    assert signal.direction == "BUY_YES"
    assert signal.edge >= 0.07


def test_strong_down_signal_produces_buy_no() -> None:
    """-20bps → BUY_NO with edge >= 0.07."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=99.80,
            poly_mid_at_entry=0.50,
            taker_buy_vol=500.0,
            taker_sell_vol=2000.0,
            poly_spread_cents=4.0,
        ),
    )
    assert signal.direction == "BUY_NO"
    assert signal.edge >= 0.07


def test_fill_mode_is_taker() -> None:
    """BasisComposite always uses taker fill mode."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(px_at_entry=100.2, poly_spread_cents=4.0),
    )
    if signal.direction != "PASS":
        assert signal.fill_mode == "taker"


def test_edge_is_bounded() -> None:
    """Edge should never exceed max_edge=0.12."""
    signal = BasisCompositeConfig().generate_signal(
        _snapshot(
            px_at_entry=101.0,  # 100 bps — extreme move
            poly_mid_at_entry=0.50,
            taker_buy_vol=5000.0,
            taker_sell_vol=100.0,
            poly_spread_cents=4.0,
        ),
    )
    if signal.direction != "PASS":
        assert signal.edge <= 0.12


def test_configurable_weights() -> None:
    """w_basis=0, w_flow=0 → pure momentum behavior."""
    config = BasisCompositeConfig(w_basis=0.0, w_flow=0.0)
    signal = config.generate_signal(
        _snapshot(
            px_at_entry=100.2,
            poly_mid_at_entry=0.50,
            poly_spread_cents=4.0,
        ),
    )
    # With only momentum, a 20bps move should still produce a signal
    assert signal.direction in ("BUY_YES", "BUY_NO")
