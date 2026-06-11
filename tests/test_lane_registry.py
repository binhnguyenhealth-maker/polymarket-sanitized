"""Phase 1.2: exact enabled-lane-set registry test.

Prevents accidental re-enablement of clone lanes that double-count
shared trades with their parent lanes.
"""
from __future__ import annotations

from pathlib import Path


def test_exact_enabled_lane_set():
    """Phase 1.2: exactly 13 lanes enabled after clone cleanup."""
    from polybot.research.multi_lane_runner import build_lane_specs

    specs = build_lane_specs(
        journal_path=Path("data/paper_trades.jsonl"),
        state_path=Path("data/paper_trade_state.json"),
    )
    enabled_ids = sorted(s.lane_id for s in specs if s.enabled)
    expected = sorted([
        "momentum_control",
        "momentum_sol_5m",
        "confluence_sol_btc_5m",
        "poly_confirmation",
        "flow_confirmed",
        "time_of_day",
        "voting_5_sol_5m",
        "sweet_spot_mid",
        "sweet_spot_60s",
        "candle_sniper",
        "hourly_sniper_1h",
        "daily_sniper_1440",
        "contrarian_extreme",
    ])
    assert enabled_ids == expected, f"Expected {expected}, got {enabled_ids}"


def test_disabled_clones_have_phase_comment():
    """Verify all 6 Phase 1.2 disabled clones are present and disabled."""
    from polybot.research.multi_lane_runner import build_lane_specs

    specs = build_lane_specs(
        journal_path=Path("data/paper_trades.jsonl"),
        state_path=Path("data/paper_trade_state.json"),
    )
    clone_ids = {
        "flow_confirmed_sol",
        "flow_confirmed_btc",
        "flow_confirmed_doge",
        "flow_confirmed_21_23utc",
        "sweet_spot_60s_sol",
        "poly_confirmation_sol_doge_5m",
    }
    spec_map = {s.lane_id: s for s in specs}
    for clone_id in clone_ids:
        assert clone_id in spec_map, f"Clone {clone_id} missing from registry"
        assert not spec_map[clone_id].enabled, f"Clone {clone_id} should be disabled"


def test_momentum_sol_5m_is_not_disabled():
    """momentum_sol_5m is NOT a strict clone -- different filter logic. Must stay enabled."""
    from polybot.research.multi_lane_runner import build_lane_specs

    specs = build_lane_specs(
        journal_path=Path("data/paper_trades.jsonl"),
        state_path=Path("data/paper_trade_state.json"),
    )
    sol_spec = next(s for s in specs if s.lane_id == "momentum_sol_5m")
    assert sol_spec.enabled, "momentum_sol_5m must remain enabled (not a strict clone)"
