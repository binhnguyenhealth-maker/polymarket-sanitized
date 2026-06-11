from __future__ import annotations

from pathlib import Path

from polybot.research.challenger_strategies import SweetSpot60sConfig, SweetSpotMidConfig
from polybot.research.multi_lane_runner import build_lane_specs
from polybot.research.strategy_config import DecisionSnapshot


def _snapshot(**overrides: object) -> DecisionSnapshot:
    base: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 0,
        "px_open": 100.0,
        "px_at_entry": 100.12,
        "n_binance_ticks_to_entry": 30,
        "realized_vol_to_entry": 0.002,
        "poly_bid_at_entry": 0.54,
        "poly_ask_at_entry": 0.56,
        "poly_spread_cents": 2.0,
        "chainlink_open": None,
        "entry_time_s": 120,
        "excess_kurtosis_to_entry": 0.0,
        "ewma_vol_to_entry": 0.0018,
        "poly_mid_at_entry": 0.55,
    }
    base.update(overrides)
    return DecisionSnapshot(**base)


def test_sweet_spot_mid_only_trades_5m_windows_inside_mid_band() -> None:
    config = SweetSpotMidConfig()

    in_band = config.generate_signal(_snapshot(poly_mid_at_entry=0.55))
    assert in_band.direction == "BUY_YES"

    assert config.generate_signal(_snapshot(poly_mid_at_entry=0.44)).direction == "PASS"
    assert config.generate_signal(_snapshot(poly_mid_at_entry=0.66)).direction == "PASS"
    assert config.generate_signal(_snapshot(poly_mid_at_entry=None)).direction == "PASS"
    assert config.generate_signal(_snapshot(duration_minutes=15)).direction == "PASS"


def test_sweet_spot_60s_overrides_5m_entry_time_only() -> None:
    config = SweetSpot60sConfig()

    assert config.get_entry_time(5) == 60
    assert config.get_entry_time(15) == 360


def test_sweet_spot_lanes_are_registered_and_enabled() -> None:
    specs = build_lane_specs(
        journal_path=Path("/tmp/paper_trades.jsonl"),
        state_path=Path("/tmp/paper_trade_state.json"),
    )
    by_id = {spec.lane_id: spec for spec in specs}

    assert by_id["sweet_spot_mid"].enabled is True
    assert by_id["sweet_spot_mid"].strategy_factory is SweetSpotMidConfig
    assert by_id["sweet_spot_60s"].enabled is True
    assert by_id["sweet_spot_60s"].strategy_factory is SweetSpot60sConfig
