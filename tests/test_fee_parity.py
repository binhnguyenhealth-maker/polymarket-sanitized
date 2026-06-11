"""Phase 3d: Fee parity — backtest _taker_fee_per_share vs live dynamic_taker_fee_rate.

Ensures the backtest engine's fee formula matches polybot.costs exactly across
a representative price grid. Any drift here would bias pnl comparisons in
phase2_per_lane_compare.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import backtest_engine_v2 as bt  # noqa: E402
from polybot.costs import dynamic_taker_fee_rate  # noqa: E402


PRICE_GRID = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
              0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]


def test_taker_fee_parity_across_price_grid():
    max_diff = 0.0
    worst = None
    for p in PRICE_GRID:
        bt_fee = bt._taker_fee_per_share(p)
        live_rate = dynamic_taker_fee_rate(p)  # returns rate, need p*rate
        live_fee = p * live_rate
        diff = abs(bt_fee - live_fee)
        if diff > max_diff:
            max_diff = diff
            worst = (p, bt_fee, live_fee)
    assert max_diff < 1e-12, (
        f"fee drift: worst p={worst[0]} bt={worst[1]:.9f} live={worst[2]:.9f} "
        f"diff={max_diff:.2e}"
    )


def test_taker_fee_edge_cases():
    # p<=0 or p>=1 → zero fee
    assert bt._taker_fee_per_share(0.0) == 0.0
    assert bt._taker_fee_per_share(1.0) == 0.0
    assert bt._taker_fee_per_share(-0.1) == 0.0
    assert bt._taker_fee_per_share(1.1) == 0.0
    # p=0.50 → peak fee
    assert abs(bt._taker_fee_per_share(0.50) - 0.5 * 0.072 * 0.5 * 0.5) < 1e-12


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
