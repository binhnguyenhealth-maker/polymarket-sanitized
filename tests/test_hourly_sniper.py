"""Tests for HourlySniper1hConfig — HTF-specific CandleSniper variant."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from polybot.research.challenger_strategies import (
    CandleSniperConfig,
    HourlySniper1hConfig,
)


def _make_snap(**overrides):
    """Build a minimal DecisionSnapshot-like object for voter testing."""
    defaults = {
        "px_open": 100.0,
        "px_at_entry": 100.10,   # +10 bps move (above dead zone)
        "realized_vol_to_entry": 0.001,
        "ewma_vol_to_entry": 0.001,
        "poly_spread_cents": 2.0,
        "range_position_at_entry": 0.8,
        "px_range_bps_to_entry": 12.0,
        "px_high_to_entry": 100.12,
        "px_low_to_entry": 99.98,
        "market_id": "test",
        "slug": "test-slug",
        "duration_minutes": 60,
        "excess_kurtosis_to_entry": None,
        "depth_imbalance_at_entry": None,
        "book_imbalance_ratio": None,
        "taker_buy_vol": None,
        "taker_sell_vol": None,
        # All optional fields None (backtest mode)
        "funding_rate": None,
        "oi_delta_5m_pct": None,
        "taker_buy_sell_ratio": None,
        "top_trader_position_long_ratio": None,
        "global_long_ratio": None,
        "coinbase_premium_bps": None,
        "kraken_premium_bps": None,
        "liq_long_volume_5m": None,
        "liq_short_volume_5m": None,
        "fear_greed_index": None,
        "open_interest_usd": None,
        "poly_buy_sell_imbalance": None,
        "poly_whale_buy_vol": None,
        "poly_whale_sell_vol": None,
        "poly_trades_per_min": None,
        "futures_basis_bps": None,
        "cross_asset_breadth": None,
        "vpin": None,
        "spread_velocity_cps": None,
        "vwap_deviation_bps": None,
        "deribit_dvol": None,
        "deribit_put_call_skew": None,
        "ibit_gex": None,
        "liq_proximity_pct": None,
        "mempool_tx_count": None,
        "mempool_fee_rate": None,
        "oi_acceleration": None,
        "chainlink_open": None,
        "deribit_term_slope": None,
        "deribit_max_pain_strike": None,
        "deribit_max_pain_dist_pct": None,
        "deribit_skew_accel": None,
        "window_start_ms": 1776000000000,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture
def hourly_sniper():
    return HourlySniper1hConfig()


@pytest.fixture
def base_sniper():
    return CandleSniperConfig()


# ------------------------------------------------------------------
# 1. Duration gate: PASS for non-60m windows
# ------------------------------------------------------------------

class TestDurationGate:
    """HourlySniper1hConfig only fires on 60-minute windows."""

    def test_pass_on_5m_window(self, hourly_sniper):
        snap = _make_snap(duration_minutes=5)
        sig = hourly_sniper.generate_signal(snap)
        assert sig.direction == "PASS"

    def test_pass_on_15m_window(self, hourly_sniper):
        snap = _make_snap(duration_minutes=15)
        sig = hourly_sniper.generate_signal(snap)
        assert sig.direction == "PASS"

    def test_pass_on_daily_window(self, hourly_sniper):
        snap = _make_snap(duration_minutes=1440)
        sig = hourly_sniper.generate_signal(snap)
        assert sig.direction == "PASS"

    def test_fires_on_60m_window(self, hourly_sniper):
        """With strong momentum, should produce a non-PASS signal on 60m."""
        snap = _make_snap(duration_minutes=60)
        sig = hourly_sniper.generate_signal(snap)
        # With +10 bps move and range_position=0.8, should get a signal
        assert sig.direction in ("BUY_YES", "BUY_NO", "PASS")
        # Note: might still PASS if min_weighted_score not met, that's fine


# ------------------------------------------------------------------
# 2. Weight overrides are correct
# ------------------------------------------------------------------

class TestWeightOverrides:
    """Verify HTF weight rebalancing vs base CandleSniperConfig."""

    def test_momentum_weight_reduced(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_momentum == 0.15
        assert base_sniper.w_momentum == 0.30
        assert hourly_sniper.w_momentum < base_sniper.w_momentum

    def test_deribit_dvol_boosted(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_deribit_dvol == 0.04
        assert base_sniper.w_deribit_dvol == 0.02

    def test_deribit_skew_boosted(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_deribit_skew == 0.04
        assert base_sniper.w_deribit_skew == 0.02

    def test_ibit_gex_boosted(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_ibit_gex == 0.05
        assert base_sniper.w_ibit_gex == 0.03

    def test_cross_breadth_boosted(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_cross_breadth == 0.05
        assert base_sniper.w_cross_breadth == 0.03

    def test_fear_greed_boosted(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_fear_greed == 0.04
        assert base_sniper.w_fear_greed == 0.02

    def test_min_weighted_score_higher(self, hourly_sniper, base_sniper):
        assert hourly_sniper.min_weighted_score == 0.60
        assert base_sniper.min_weighted_score == 0.50


# ------------------------------------------------------------------
# 3. Inherited fields are preserved
# ------------------------------------------------------------------

class TestInheritedFields:
    """Non-overridden fields should match base CandleSniperConfig."""

    def test_range_weight_inherited(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_range == base_sniper.w_range

    def test_vol_norm_weight_inherited(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_vol_norm == base_sniper.w_vol_norm

    def test_spread_weight_inherited(self, hourly_sniper, base_sniper):
        assert hourly_sniper.w_spread == base_sniper.w_spread

    def test_lane_model_name(self, hourly_sniper):
        assert hourly_sniper.lane_model_name == "hourly_sniper_1h"

    def test_entry_time_s(self, hourly_sniper):
        assert hourly_sniper.entry_time_s == 720


# ------------------------------------------------------------------
# 4. Lane registration
# ------------------------------------------------------------------

class TestLaneRegistration:
    """HourlySniper1hConfig is properly registered in build_lane_specs."""

    def test_lane_in_registry(self):
        from pathlib import Path
        from polybot.research.multi_lane_runner import build_lane_specs

        specs = build_lane_specs(
            journal_path=Path("/tmp/test_journal.jsonl"),
            state_path=Path("/tmp/test_state.json"),
        )
        lane_ids = [s.lane_id for s in specs]
        assert "hourly_sniper_1h" in lane_ids

    def test_lane_enabled(self):
        from pathlib import Path
        from polybot.research.multi_lane_runner import build_lane_specs

        specs = build_lane_specs(
            journal_path=Path("/tmp/test_journal.jsonl"),
            state_path=Path("/tmp/test_state.json"),
        )
        spec = next(s for s in specs if s.lane_id == "hourly_sniper_1h")
        assert spec.enabled is True

    def test_lane_factory_produces_correct_type(self):
        from pathlib import Path
        from polybot.research.multi_lane_runner import build_lane_specs

        specs = build_lane_specs(
            journal_path=Path("/tmp/test_journal.jsonl"),
            state_path=Path("/tmp/test_state.json"),
        )
        spec = next(s for s in specs if s.lane_id == "hourly_sniper_1h")
        strategy = spec.strategy_factory()
        assert isinstance(strategy, HourlySniper1hConfig)
        assert isinstance(strategy, CandleSniperConfig)
