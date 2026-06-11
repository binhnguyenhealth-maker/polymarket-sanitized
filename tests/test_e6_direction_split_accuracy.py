"""E6 regression tests — direction-split `_MOMENTUM_ACC_TABLE`.

Per pre-reg E6 (coordination/claude_E6_direction_split_accuracy_pre_
reg_2026-04-21.md), locked at commit 39f490b + a97ea7c. Code change
shipped in this pre-reg deployment commit.

Verifies:
1. Direction-split tables have expected values (matches pre-reg §9).
2. _momentum_accuracy dispatches correctly on direction.
3. None/invalid direction falls back to direction-agnostic table
   (backward compatibility).
4. Per-asset multiplier applies consistently across dispatch paths.
5. BUY_NO accuracy is strictly lower than BUY_YES in low-magnitude
   buckets ([3,5) and [5,8)) — the motivating evidence.
"""
from __future__ import annotations

import pytest

from polybot.research.strategy_config import (
    StrategyConfig,
    _MOMENTUM_ACC_TABLE,
    _MOMENTUM_ACC_TABLE_NO,
    _MOMENTUM_ACC_TABLE_YES,
    _ASSET_ACC_MULTIPLIER,
)


# ---------------------------------------------------------------------------
# Table-level tests
# ---------------------------------------------------------------------------


def test_buy_yes_table_matches_pre_reg() -> None:
    """Pre-reg §9 BUY_YES values must be preserved exactly."""
    assert _MOMENTUM_ACC_TABLE_YES == [
        (3.0, 0.35),
        (5.0, 0.30),
        (8.0, 0.52),
        (15.0, 0.53),
    ]


def test_buy_no_table_matches_pre_reg() -> None:
    """Pre-reg §9 BUY_NO values must be preserved exactly."""
    assert _MOMENTUM_ACC_TABLE_NO == [
        (3.0, 0.19),
        (5.0, 0.21),
        (8.0, 0.52),
        (15.0, 0.57),
    ]


def test_direction_agnostic_table_unchanged() -> None:
    """Fallback table (wave1-1 commit 6c707e2) unchanged by E6."""
    assert _MOMENTUM_ACC_TABLE == [
        (3.0, 0.30),
        (5.0, 0.28),
        (8.0, 0.56),
        (15.0, 0.59),
    ]


# ---------------------------------------------------------------------------
# Dispatch tests
# ---------------------------------------------------------------------------


def test_dispatch_buy_yes_low_magnitude() -> None:
    """[3,5) BUY_YES should use BUY_YES table value (0.35), not agnostic (0.30)."""
    acc = StrategyConfig._momentum_accuracy(4.0, direction="BUY_YES")
    assert acc == 0.35


def test_dispatch_buy_no_low_magnitude() -> None:
    """[3,5) BUY_NO should use BUY_NO table value (0.19), not agnostic (0.30)."""
    acc = StrategyConfig._momentum_accuracy(4.0, direction="BUY_NO")
    assert acc == 0.19


def test_dispatch_buy_yes_mid_magnitude() -> None:
    """[5,8) BUY_YES = 0.30; agnostic = 0.28."""
    acc = StrategyConfig._momentum_accuracy(6.0, direction="BUY_YES")
    assert acc == 0.30


def test_dispatch_buy_no_mid_magnitude() -> None:
    """[5,8) BUY_NO = 0.21; agnostic = 0.28."""
    acc = StrategyConfig._momentum_accuracy(6.0, direction="BUY_NO")
    assert acc == 0.21


def test_dispatch_high_magnitude_symmetric() -> None:
    """[8,15) BUY_YES and BUY_NO both 0.52 — symmetric in high-move regime."""
    acc_yes = StrategyConfig._momentum_accuracy(10.0, direction="BUY_YES")
    acc_no = StrategyConfig._momentum_accuracy(10.0, direction="BUY_NO")
    assert acc_yes == 0.52
    assert acc_no == 0.52


def test_dispatch_very_high_magnitude() -> None:
    """[15,∞) BUY_YES = 0.53 vs BUY_NO = 0.57; agnostic = 0.59."""
    acc_yes = StrategyConfig._momentum_accuracy(20.0, direction="BUY_YES")
    acc_no = StrategyConfig._momentum_accuracy(20.0, direction="BUY_NO")
    assert acc_yes == 0.53
    assert acc_no == 0.57


def test_low_magnitude_asymmetry_matches_pre_reg() -> None:
    """Low-magnitude asymmetry is the E6 motivation:
    BUY_YES [3,5) 0.35 vs BUY_NO [3,5) 0.19 → gap 0.16."""
    yes = StrategyConfig._momentum_accuracy(4.0, direction="BUY_YES")
    no = StrategyConfig._momentum_accuracy(4.0, direction="BUY_NO")
    assert yes - no == pytest.approx(0.16, abs=1e-9)
    assert no < yes, f"BUY_NO ({no}) should be less than BUY_YES ({yes})"


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


def test_no_direction_falls_back_to_agnostic() -> None:
    """direction=None must produce the old direction-agnostic behavior."""
    for move_bps, expected in [(4.0, 0.30), (6.0, 0.28), (10.0, 0.56), (20.0, 0.59)]:
        acc = StrategyConfig._momentum_accuracy(move_bps)
        assert acc == expected, f"move={move_bps}: got {acc}, expected {expected}"


def test_invalid_direction_falls_back_to_agnostic() -> None:
    """Any direction outside the split table (e.g. "PASS") falls back safely."""
    for bad_dir in ("PASS", "BUY", "", "SELL_NO"):
        acc = StrategyConfig._momentum_accuracy(4.0, direction=bad_dir)
        assert acc == 0.30, f"direction={bad_dir!r}: got {acc}, expected agnostic 0.30"


# ---------------------------------------------------------------------------
# Per-asset multiplier interaction
# ---------------------------------------------------------------------------


def test_sol_multiplier_applies_on_buy_yes_split() -> None:
    """SOL 1.23x multiplier should scale BUY_YES table value."""
    assert _ASSET_ACC_MULTIPLIER.get("sol") == 1.23
    acc = StrategyConfig._momentum_accuracy(4.0, asset="sol", direction="BUY_YES")
    # BUY_YES [3,5) = 0.35, × 1.23 = 0.4305
    assert acc == pytest.approx(0.4305, abs=1e-4)


def test_sol_multiplier_applies_on_buy_no_split() -> None:
    """SOL 1.23x should also scale BUY_NO table value.
    (0.19 × 1.23 = 0.2337)"""
    acc = StrategyConfig._momentum_accuracy(4.0, asset="sol", direction="BUY_NO")
    assert acc == pytest.approx(0.2337, abs=1e-4)


def test_non_sol_asset_no_multiplier() -> None:
    """Assets not in _ASSET_ACC_MULTIPLIER get 1.0x (unchanged)."""
    for asset in ("btc", "eth", "doge", "xrp", "bnb"):
        assert _ASSET_ACC_MULTIPLIER.get(asset, 1.0) == 1.0
        acc = StrategyConfig._momentum_accuracy(4.0, asset=asset, direction="BUY_YES")
        assert acc == 0.35, f"{asset}: got {acc}, expected 0.35 (no multiplier)"


def test_accuracy_clamped_to_valid_range() -> None:
    """Accuracy is clamped to (0.01, 0.99). SOL multiplier on high acc
    should not exceed 0.99."""
    # Direction-agnostic [15,∞) = 0.59 × 1.23 = 0.7257 (not clamped)
    acc = StrategyConfig._momentum_accuracy(20.0, asset="sol")
    assert 0.01 < acc < 0.99


# ---------------------------------------------------------------------------
# EV math validation (pre-reg §10)
# ---------------------------------------------------------------------------


def test_ev_at_fill_price_054() -> None:
    """Pre-reg §10 numbers: at fill_price=0.54, compute EV per cell."""
    # EV = acc * (1 - fp) - (1 - acc) * fp = acc * 0.46 - (1 - acc) * 0.54
    def ev(acc: float, fp: float = 0.54) -> float:
        return acc * (1 - fp) - (1 - acc) * fp

    # BUY_NO cells (pre-reg §10, 3-decimal)
    assert ev(0.19) == pytest.approx(-0.350, abs=1e-3)
    assert ev(0.21) == pytest.approx(-0.330, abs=1e-3)
    assert ev(0.52) == pytest.approx(-0.020, abs=1e-3)
    assert ev(0.57) == pytest.approx(+0.030, abs=1e-3)

    # BUY_YES cells
    assert ev(0.35) == pytest.approx(-0.190, abs=1e-3)
    assert ev(0.30) == pytest.approx(-0.240, abs=1e-3)
    assert ev(0.52) == pytest.approx(-0.020, abs=1e-3)
    assert ev(0.53) == pytest.approx(-0.010, abs=1e-3)

    # Direction-agnostic cells (for comparison)
    assert ev(0.56) == pytest.approx(+0.020, abs=1e-3)
    assert ev(0.59) == pytest.approx(+0.050, abs=1e-3)


def test_buy_no_8_15_flips_from_pass_to_reject() -> None:
    """Core E6 operational claim: BUY_NO [8,15) goes from EV +0.020
    (direction-agnostic PASS) to EV -0.020 (direction-split REJECT)."""
    ev_agnostic = StrategyConfig._momentum_accuracy(10.0) * 0.46 - (1 - StrategyConfig._momentum_accuracy(10.0)) * 0.54
    ev_split = (StrategyConfig._momentum_accuracy(10.0, direction="BUY_NO") * 0.46
                - (1 - StrategyConfig._momentum_accuracy(10.0, direction="BUY_NO")) * 0.54)
    assert ev_agnostic > 0, f"direction-agnostic passes: {ev_agnostic}"
    assert ev_split < 0, f"direction-split rejects: {ev_split}"
    assert ev_agnostic - ev_split == pytest.approx(0.04, abs=1e-3)
