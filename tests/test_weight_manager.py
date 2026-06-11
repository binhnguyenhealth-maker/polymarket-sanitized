"""Tests for adaptive voter weight manager (Phase 1)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from polybot.research.challenger_strategies import SCORING_DIRECTION_NEUTRAL_VOTERS
from polybot.research.weight_manager import (
    BOOST_MULTIPLIER,
    CUT_MULTIPLIER,
    DIRECTION_NEUTRAL_VOTERS,
    MIN_TRADES_FOR_CUT,
    MIN_TRADES_FOR_DISABLE,
    ROLLING_WINDOW,
    VoterStats,
    VoterWeightManager,
    WR_BOOST_THRESHOLD,
    WR_CUT_THRESHOLD,
    WR_DISABLE_THRESHOLD,
    _direction_matches_resolution,
    adaptive_weights_enabled,
)


# ---------------------------------------------------------------------------
# Helper: base weights dict matching CandleSniperConfig defaults
# ---------------------------------------------------------------------------

BASE_WEIGHTS = {
    "momentum": 0.30,
    "range_position": 0.18,
    "vol_normalized_move": 0.14,
    "spread": 0.08,
    "book_imbalance": 0.05,
    "book_velocity": 0.03,
    "cvd": 0.06,
    "autocorr": 0.05,
    "hurst": 0.04,
    "ha": 0.04,
    "entropy": 0.03,
    "funding": 0.04,
    "oi_delta": 0.03,
    "taker_flow": 0.03,
    "smart_money": 0.04,
    "coinbase_premium": 0.03,
    "liq_cascade": 0.03,
}


# ---------------------------------------------------------------------------
# VoterStats unit tests
# ---------------------------------------------------------------------------

class TestVoterStats:
    def test_initial_state(self):
        vs = VoterStats(name="momentum")
        assert vs.total_votes == 0
        assert vs.votes_correct == 0
        assert vs.win_rate == 0.0
        assert vs.recent_win_rate == 0.0
        assert vs.is_enabled is True

    def test_record_outcomes(self):
        vs = VoterStats(name="momentum")
        vs.record_outcome(True)
        vs.record_outcome(True)
        vs.record_outcome(False)

        assert vs.total_votes == 3
        assert vs.votes_correct == 2
        assert abs(vs.win_rate - 2 / 3) < 1e-9
        assert abs(vs.recent_win_rate - 2 / 3) < 1e-9

    def test_rolling_window_bounded(self):
        vs = VoterStats(name="test")
        # Fill well beyond window to trigger trims
        for _ in range(ROLLING_WINDOW * 3):
            vs.record_outcome(True)
        assert len(vs.last_30_results) <= ROLLING_WINDOW
        # The recent_win_rate still uses only the last ROLLING_WINDOW
        assert abs(vs.recent_win_rate - 1.0) < 1e-9

    def test_serialization_round_trip(self):
        vs = VoterStats(name="spread")
        for i in range(10):
            vs.record_outcome(i % 3 == 0)
        d = vs.to_dict()
        vs2 = VoterStats.from_dict(d)
        assert vs2.name == "spread"
        assert vs2.total_votes == 10
        assert vs2.votes_correct == vs.votes_correct
        assert vs2.last_30_results == vs.last_30_results[-ROLLING_WINDOW:]


# ---------------------------------------------------------------------------
# Direction matching
# ---------------------------------------------------------------------------

class TestDirectionMatching:
    def test_buy_yes_matches_up(self):
        assert _direction_matches_resolution("BUY_YES", "UP") is True

    def test_buy_no_matches_down(self):
        assert _direction_matches_resolution("BUY_NO", "DOWN") is True

    def test_buy_yes_does_not_match_down(self):
        assert _direction_matches_resolution("BUY_YES", "DOWN") is False

    def test_buy_no_does_not_match_up(self):
        assert _direction_matches_resolution("BUY_NO", "UP") is False

    def test_unknown_resolution(self):
        assert _direction_matches_resolution("BUY_YES", "UNKNOWN") is False


# ---------------------------------------------------------------------------
# Feature flag
# ---------------------------------------------------------------------------

class TestFeatureFlag:
    def test_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("ADAPTIVE_WEIGHTS_ENABLED", raising=False)
        assert adaptive_weights_enabled() is False

    def test_enabled_true(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "true")
        assert adaptive_weights_enabled() is True

    def test_enabled_1(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "1")
        assert adaptive_weights_enabled() is True

    def test_enabled_yes(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "yes")
        assert adaptive_weights_enabled() is True

    def test_disabled_false(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "false")
        assert adaptive_weights_enabled() is False

    def test_disabled_empty(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "")
        assert adaptive_weights_enabled() is False


# ---------------------------------------------------------------------------
# VoterWeightManager core tests
# ---------------------------------------------------------------------------

class TestVoterWeightManager:
    def test_no_history_returns_base_weights(self):
        mgr = VoterWeightManager()
        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        # With no history, weights should be renormalized base (unchanged ratios)
        total = sum(result.values())
        assert abs(total - 1.0) < 1e-9
        # Ratio between momentum and range should be preserved
        ratio = result["momentum"] / result["range_position"]
        expected_ratio = BASE_WEIGHTS["momentum"] / BASE_WEIGHTS["range_position"]
        assert abs(ratio - expected_ratio) < 1e-6

    def test_boost_when_wr_above_55(self):
        """Voter with WR > 55% over 20 trades gets boosted."""
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("momentum")
        # 15 correct out of 20 = 75% WR
        for i in range(20):
            stats.record_outcome(i < 15)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        # Momentum should be boosted relative to others that weren't adjusted.
        # Compare ratio: boosted momentum / unchanged range_position should be
        # higher than the original ratio.
        original_ratio = BASE_WEIGHTS["momentum"] / BASE_WEIGHTS["range_position"]
        result_ratio = result["momentum"] / result["range_position"]
        assert result_ratio > original_ratio

    def test_cut_when_wr_below_40(self):
        """Voter with WR < 40% over 20 trades gets cut."""
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("spread")
        # 5 correct out of 20 = 25% WR
        for i in range(20):
            stats.record_outcome(i < 5)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        # Spread should be cut relative to others
        assert result["spread"] < BASE_WEIGHTS["spread"]

    def test_auto_disable_when_wr_below_30_over_30(self):
        """Voter with WR < 30% over 30 trades gets disabled (weight = 0)."""
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("entropy")
        # 5 correct out of 30 = 16.7% WR
        for i in range(30):
            stats.record_outcome(i < 5)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        assert result["entropy"] == 0.0
        assert stats.is_enabled is False

    def test_renormalization_sums_to_one(self):
        """After any adjustments, weights must sum to 1.0."""
        mgr = VoterWeightManager()

        # Boost momentum
        stats_m = mgr._ensure_voter("momentum")
        for _ in range(20):
            stats_m.record_outcome(True)

        # Cut spread
        stats_s = mgr._ensure_voter("spread")
        for i in range(20):
            stats_s.record_outcome(i < 5)

        # Disable entropy
        stats_e = mgr._ensure_voter("entropy")
        for i in range(30):
            stats_e.record_outcome(i < 3)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        total = sum(result.values())
        assert abs(total - 1.0) < 1e-9

    def test_no_adjustment_with_few_trades(self):
        """Fewer than 20 trades: no cut/boost applied."""
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("momentum")
        # Only 10 trades (all wrong)
        for _ in range(10):
            stats.record_outcome(False)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        # Weights should be same ratios as base (just renormalized)
        ratio = result["momentum"] / result["range_position"]
        expected = BASE_WEIGHTS["momentum"] / BASE_WEIGHTS["range_position"]
        assert abs(ratio - expected) < 1e-6

    def test_disable_requires_30_not_20(self):
        """Auto-disable needs 30 trades, not 20."""
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("entropy")
        # 25 trades, all wrong -> WR = 0%, but only 25 trades
        for _ in range(25):
            stats.record_outcome(False)

        result = mgr.get_dynamic_weights(dict(BASE_WEIGHTS))
        # Should NOT be disabled (only 25 < 30), but should be cut (25 >= 20, WR < 40%)
        assert result["entropy"] > 0.0  # not disabled
        assert result["entropy"] < BASE_WEIGHTS["entropy"]  # but cut


# ---------------------------------------------------------------------------
# Outcome registration
# ---------------------------------------------------------------------------

class TestOutcomeRegistration:
    def test_register_outcome_directional_correct(self):
        mgr = VoterWeightManager()
        votes = {"momentum": (0.8, "BUY_YES")}
        mgr.register_outcome("slug-1", "UP", votes=votes)
        stats = mgr._stats["momentum"]
        assert stats.total_votes == 1
        assert stats.votes_correct == 1

    def test_register_outcome_directional_incorrect(self):
        mgr = VoterWeightManager()
        votes = {"momentum": (0.8, "BUY_YES")}
        mgr.register_outcome("slug-1", "DOWN", votes=votes)
        stats = mgr._stats["momentum"]
        assert stats.total_votes == 1
        assert stats.votes_correct == 0

    def test_register_outcome_neutral_voter_correct(self):
        """Direction-neutral voter is correct whenever the trade wins."""
        mgr = VoterWeightManager()
        votes = {"autocorr": (-0.7, "BUY_YES")}
        mgr.register_outcome("slug-1", "UP", votes=votes)
        stats = mgr._stats["autocorr"]
        assert stats.votes_correct == 1

    def test_register_outcome_neutral_voter_low_score(self):
        """Direction-neutral voter: correct when trade wins, regardless of score."""
        mgr = VoterWeightManager()
        votes = {"autocorr": (0.3, "BUY_YES")}
        mgr.register_outcome("slug-1", "UP", votes=votes)
        stats = mgr._stats["autocorr"]
        # Neutral voters are assessed on trade outcome, not score magnitude
        assert stats.votes_correct == 1

    def test_register_outcome_neutral_voter_losing_trade(self):
        """Direction-neutral voter is incorrect when the trade loses."""
        mgr = VoterWeightManager()
        votes = {"autocorr": (0.9, "BUY_YES")}
        mgr.register_outcome("slug-1", "DOWN", votes=votes)
        stats = mgr._stats["autocorr"]
        assert stats.votes_correct == 0

    def test_neutral_voter_set_matches_strategy_scoring_path(self):
        """Adaptive neutral attribution should match the strategy scoring path."""
        assert DIRECTION_NEUTRAL_VOTERS == SCORING_DIRECTION_NEUTRAL_VOTERS

    def test_pending_votes_flow(self):
        """Register votes for slug, then resolve later."""
        mgr = VoterWeightManager()
        mgr.register_votes_for_slug("slug-1", {
            "momentum": (0.9, "BUY_YES"),
            "spread": (0.5, "BUY_YES"),
        })
        # Resolve without passing votes explicitly
        mgr.register_outcome("slug-1", "UP")
        assert mgr._stats["momentum"].votes_correct == 1
        assert mgr._stats["spread"].votes_correct == 1

    def test_unknown_resolution_ignored(self):
        mgr = VoterWeightManager()
        votes = {"momentum": (0.8, "BUY_YES")}
        mgr.register_outcome("slug-1", "DRAW", votes=votes)
        assert "momentum" not in mgr._stats

    def test_should_save_counter(self):
        mgr = VoterWeightManager()
        assert mgr.should_save is False
        for i in range(10):
            mgr.register_outcome(f"slug-{i}", "UP", votes={"momentum": (0.5, "BUY_YES")})
        assert mgr.should_save is True
        mgr.mark_saved()
        assert mgr.should_save is False


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_save_and_load(self, tmp_path):
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("momentum")
        for i in range(15):
            stats.record_outcome(i % 2 == 0)

        path = tmp_path / "weight_state.json"
        mgr.save_state(path)
        assert path.exists()

        mgr2 = VoterWeightManager()
        mgr2.load_state(path)
        assert "momentum" in mgr2._stats
        assert mgr2._stats["momentum"].total_votes == 15
        assert mgr2._stats["momentum"].votes_correct == stats.votes_correct

    def test_load_missing_file(self, tmp_path):
        mgr = VoterWeightManager()
        mgr.load_state(tmp_path / "nonexistent.json")
        assert len(mgr._stats) == 0

    def test_load_corrupt_file(self, tmp_path):
        path = tmp_path / "corrupt.json"
        path.write_text("not json {{{")
        mgr = VoterWeightManager()
        mgr.load_state(path)
        assert len(mgr._stats) == 0

    def test_atomic_write(self, tmp_path):
        """Save uses tmp file + rename for atomicity."""
        mgr = VoterWeightManager()
        mgr._ensure_voter("test")
        path = tmp_path / "state.json"
        mgr.save_state(path)
        # Verify the file is valid JSON
        data = json.loads(path.read_text())
        assert "voters" in data
        assert "test" in data["voters"]


# ---------------------------------------------------------------------------
# Summary / dashboard display
# ---------------------------------------------------------------------------

class TestSummary:
    def test_get_summary_empty(self):
        mgr = VoterWeightManager()
        assert mgr.get_summary() == {}

    def test_get_summary_with_data(self):
        mgr = VoterWeightManager()
        stats = mgr._ensure_voter("momentum")
        stats.record_outcome(True)
        stats.record_outcome(True)
        stats.record_outcome(False)

        summary = mgr.get_summary()
        assert "momentum" in summary
        m = summary["momentum"]
        assert m["total_votes"] == 3
        assert m["votes_correct"] == 2
        assert abs(m["win_rate"] - 2 / 3) < 0.01
        assert m["recent_sample"] == 3
        assert m["is_enabled"] is True


# ---------------------------------------------------------------------------
# Integration: CandleSniperConfig with weight_manager
# ---------------------------------------------------------------------------

def _make_snap(**overrides):
    """Build a minimal DecisionSnapshot for CandleSniper testing."""
    defaults = dict(
        asset="btc",
        duration_minutes=5,
        window_start_ms=1000,
        px_open=100.0,
        px_at_entry=100.5,  # +50 bps momentum (above 3 bps dead zone)
        n_binance_ticks_to_entry=50,
        realized_vol_to_entry=0.001,
        poly_bid_at_entry=0.48,
        poly_ask_at_entry=0.52,
        poly_spread_cents=4.0,
        chainlink_open=100.0,
        entry_time_s=30,
        range_position_at_entry=0.8,
        px_high_to_entry=101.0,
        px_low_to_entry=99.5,
        px_range_bps_to_entry=150.0,
        ewma_vol_to_entry=0.0008,
        excess_kurtosis_to_entry=2.5,
        book_imbalance_ratio=0.3,
        depth_imbalance_at_entry=0.2,
        taker_buy_vol=5000.0,
        taker_sell_vol=3000.0,
    )
    defaults.update(overrides)
    from polybot.research.strategy_config import DecisionSnapshot
    return DecisionSnapshot(**defaults)


class TestCandleSniperIntegration:
    def test_static_weights_when_no_manager(self):
        """Without weight_manager, CandleSniperConfig uses static weights."""
        from polybot.research.challenger_strategies import CandleSniperConfig
        config = CandleSniperConfig()
        assert config.weight_manager is None
        snap = _make_snap()
        sig = config.generate_signal(snap)
        # Should produce a signal (momentum is above dead zone)
        assert sig.direction in ("BUY_YES", "BUY_NO", "PASS")

    def test_static_weights_when_flag_disabled(self, monkeypatch):
        """With weight_manager set but env flag off, uses static weights."""
        monkeypatch.delenv("ADAPTIVE_WEIGHTS_ENABLED", raising=False)
        from polybot.research.challenger_strategies import CandleSniperConfig
        mgr = VoterWeightManager()
        config = CandleSniperConfig(weight_manager=mgr)
        snap = _make_snap()
        sig = config.generate_signal(snap)
        assert sig.direction in ("BUY_YES", "BUY_NO", "PASS")

    def test_dynamic_weights_when_flag_enabled(self, monkeypatch):
        """With weight_manager set and env flag on, uses dynamic weights."""
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "true")
        from polybot.research.challenger_strategies import CandleSniperConfig
        mgr = VoterWeightManager()
        config = CandleSniperConfig(weight_manager=mgr)
        snap = _make_snap()
        sig = config.generate_signal(snap)
        # Should still produce a valid signal
        assert sig.direction in ("BUY_YES", "BUY_NO", "PASS")

    def test_votes_stored_for_slug_when_manager_present(self, monkeypatch):
        """When weight_manager is set and signal is not PASS, voter scores
        are stored for later outcome feedback."""
        monkeypatch.delenv("ADAPTIVE_WEIGHTS_ENABLED", raising=False)
        from polybot.research.challenger_strategies import CandleSniperConfig
        mgr = VoterWeightManager()
        config = CandleSniperConfig(weight_manager=mgr)

        snap = _make_snap()
        # Add a slug attribute for the pending vote tracking
        # DecisionSnapshot is frozen, so we use a SimpleNamespace wrapper approach
        # Actually, DecisionSnapshot doesn't have slug field. The generate_signal
        # checks hasattr(snap, "slug"). We test with a non-frozen mock.
        mock_snap = SimpleNamespace(**{
            k: getattr(snap, k) for k in [
                "asset", "duration_minutes", "window_start_ms",
                "px_open", "px_at_entry", "n_binance_ticks_to_entry",
                "realized_vol_to_entry", "poly_bid_at_entry", "poly_ask_at_entry",
                "poly_spread_cents", "chainlink_open", "entry_time_s",
                "range_position_at_entry", "px_high_to_entry", "px_low_to_entry",
                "px_range_bps_to_entry", "ewma_vol_to_entry",
                "excess_kurtosis_to_entry", "book_imbalance_ratio",
                "depth_imbalance_at_entry", "taker_buy_vol", "taker_sell_vol",
            ]
        })
        mock_snap.slug = "btc-test-slug"
        # Fill in missing optional fields
        mock_snap.poly_mid_at_entry = None
        mock_snap.bid_depth_at_entry = None
        mock_snap.ask_depth_at_entry = None
        mock_snap.rsi_at_entry = None
        mock_snap.rsi_at_midpoint = None
        mock_snap.book_bid_value = None
        mock_snap.book_ask_value = None
        mock_snap.book_weighted_mid = None
        mock_snap.book_n_bid_levels = None
        mock_snap.book_n_ask_levels = None
        mock_snap.book_whale_bid = None
        mock_snap.book_whale_ask = None
        mock_snap.spread_at_open = None
        mock_snap.spread_compression_rate = None
        mock_snap.funding_rate = None
        mock_snap.open_interest_usd = None
        mock_snap.oi_delta_5m_pct = None
        mock_snap.taker_buy_sell_ratio = None
        mock_snap.global_long_ratio = None
        mock_snap.top_trader_position_long_ratio = None
        mock_snap.coinbase_premium_bps = None
        mock_snap.kraken_premium_bps = None
        mock_snap.liq_long_volume_5m = None
        mock_snap.liq_short_volume_5m = None
        mock_snap.fear_greed_index = None
        mock_snap.poly_trades_per_min = None
        mock_snap.poly_avg_trade_size = None
        mock_snap.poly_buy_sell_imbalance = None
        mock_snap.poly_whale_buy_vol = None
        mock_snap.poly_whale_sell_vol = None
        mock_snap.poly_last_trade_price = None

        sig = config.generate_signal(mock_snap)
        if sig.direction != "PASS":
            # generate_signal stores voter scores on the strategy instance
            # (not directly in weight_manager) so the engine can register
            # them with the real slug after order creation.
            assert config._last_voter_scores is not None
            assert "momentum" in config._last_voter_scores
            assert "spread" in config._last_voter_scores

    def test_gather_base_weights(self):
        """_gather_base_weights returns all 39 voter weights."""
        from polybot.research.challenger_strategies import CandleSniperConfig
        config = CandleSniperConfig()
        bw = config._gather_base_weights()
        assert len(bw) == 39
        assert "momentum" in bw
        assert "liq_cascade" in bw
        assert "poly_flow" in bw
        assert "oi_momentum" in bw
        assert "wall_asymmetry" in bw
        assert abs(bw["momentum"] - 0.30) < 1e-9

    def test_dynamic_path_produces_same_direction_as_static(self, monkeypatch):
        """With no history, dynamic path should produce same result as static."""
        from polybot.research.challenger_strategies import CandleSniperConfig
        snap = _make_snap()

        # Static
        monkeypatch.delenv("ADAPTIVE_WEIGHTS_ENABLED", raising=False)
        config_static = CandleSniperConfig()
        sig_static = config_static.generate_signal(snap)

        # Dynamic (no history, weights unchanged)
        monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "true")
        mgr = VoterWeightManager()
        config_dynamic = CandleSniperConfig(weight_manager=mgr)
        sig_dynamic = config_dynamic.generate_signal(snap)

        assert sig_static.direction == sig_dynamic.direction
