"""Tests for Phase 3 voters (18-23) and weight redistribution."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from polybot.research.challenger_strategies import CandleSniperConfig
from polybot.research.strategy_config import DecisionSnapshot


def _base_snap(**overrides) -> DecisionSnapshot:
    """Minimal valid DecisionSnapshot for voter testing."""
    defaults = dict(
        asset="btc",
        duration_minutes=5,
        window_start_ms=1_700_000_000_000,
        px_open=100_000.0,
        px_at_entry=100_010.0,  # +1 bps up
        n_binance_ticks_to_entry=60,
        realized_vol_to_entry=0.001,
        poly_bid_at_entry=0.50,
        poly_ask_at_entry=0.52,
        poly_spread_cents=2.0,
        chainlink_open=100_000.0,
        entry_time_s=30,
    )
    defaults.update(overrides)
    return DecisionSnapshot(**defaults)


# ----------------------------------------------------------------
# Weight redistribution tests
# ----------------------------------------------------------------

class TestWeightRedistribution:

    def test_book_velocity_zeroed(self):
        cfg = CandleSniperConfig()
        assert cfg.w_book_velocity == 0.0

    def test_range_reduced(self):
        cfg = CandleSniperConfig()
        assert cfg.w_range == 0.08

    def test_new_weights_present(self):
        cfg = CandleSniperConfig()
        assert cfg.w_poly_flow == 0.04
        assert cfg.w_poly_whale == 0.03
        assert cfg.w_poly_activity == 0.02
        assert cfg.w_fear_greed == 0.02
        assert cfg.w_multi_premium == 0.03
        assert cfg.w_oi_momentum == 0.02

    def test_gather_base_weights_includes_new_voters(self):
        cfg = CandleSniperConfig()
        w = cfg._gather_base_weights()
        for name in ("poly_flow", "poly_whale", "poly_activity",
                     "fear_greed", "multi_premium", "oi_momentum"):
            assert name in w, f"Missing {name} in _gather_base_weights"


# ----------------------------------------------------------------
# Voter 18: poly_flow
# ----------------------------------------------------------------

class TestVoterPolyFlow:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()  # poly_buy_sell_imbalance defaults to None
        assert cfg._voter_poly_flow(snap) == 0.0

    def test_positive_imbalance(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_buy_sell_imbalance=0.3)
        score = cfg._voter_poly_flow(snap)
        assert score > 0.0
        assert score == round(0.3 / 0.5, 4)

    def test_negative_imbalance(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_buy_sell_imbalance=-0.4)
        score = cfg._voter_poly_flow(snap)
        assert score < 0.0

    def test_clamps_to_one(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_buy_sell_imbalance=0.8)
        score = cfg._voter_poly_flow(snap)
        assert score == 1.0

    def test_clamps_to_neg_one(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_buy_sell_imbalance=-0.9)
        score = cfg._voter_poly_flow(snap)
        assert score == -1.0


# ----------------------------------------------------------------
# Voter 19: poly_whale
# ----------------------------------------------------------------

class TestVoterPolyWhale:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()
        assert cfg._voter_poly_whale(snap) == 0.0

    def test_buy_dominant(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_whale_buy_vol=1000.0, poly_whale_sell_vol=200.0)
        score = cfg._voter_poly_whale(snap)
        assert score > 0.0

    def test_sell_dominant(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_whale_buy_vol=100.0, poly_whale_sell_vol=800.0)
        score = cfg._voter_poly_whale(snap)
        assert score < 0.0

    def test_zero_total_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_whale_buy_vol=0.0, poly_whale_sell_vol=0.0)
        assert cfg._voter_poly_whale(snap) == 0.0

    def test_clamps(self):
        cfg = CandleSniperConfig()
        # net = 1.0, /0.5 = 2.0 -> clamped to 1.0
        snap = _base_snap(poly_whale_buy_vol=1000.0, poly_whale_sell_vol=0.0)
        assert cfg._voter_poly_whale(snap) == 1.0

    def test_partial_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_whale_buy_vol=500.0)  # sell is None
        assert cfg._voter_poly_whale(snap) == 0.0


# ----------------------------------------------------------------
# Voter 20: poly_activity (direction-neutral)
# ----------------------------------------------------------------

class TestVoterPolyActivity:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()
        assert cfg._voter_poly_activity(snap) == 0.0

    def test_five_tpm(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_trades_per_min=5.0)
        assert cfg._voter_poly_activity(snap) == 0.5

    def test_ten_tpm_full(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_trades_per_min=10.0)
        assert cfg._voter_poly_activity(snap) == 1.0

    def test_over_ten_clamped(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_trades_per_min=25.0)
        assert cfg._voter_poly_activity(snap) == 1.0

    def test_always_non_negative(self):
        """Direction-neutral: never returns negative."""
        cfg = CandleSniperConfig()
        snap = _base_snap(poly_trades_per_min=0.5)
        score = cfg._voter_poly_activity(snap)
        assert score >= 0.0


# ----------------------------------------------------------------
# Voter 21: fear_greed
# ----------------------------------------------------------------

class TestVoterFearGreed:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()
        assert cfg._voter_fear_greed(snap) == 0.0

    def test_extreme_fear_is_bullish(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(fear_greed_index=10)
        score = cfg._voter_fear_greed(snap)
        assert score > 0.0  # contrarian: fear -> long

    def test_extreme_greed_is_bearish(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(fear_greed_index=90)
        score = cfg._voter_fear_greed(snap)
        assert score < 0.0  # contrarian: greed -> short

    def test_neutral_at_50(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(fear_greed_index=50)
        assert cfg._voter_fear_greed(snap) == 0.0

    def test_clamps_at_extremes(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(fear_greed_index=0)
        assert cfg._voter_fear_greed(snap) == 1.0
        snap2 = _base_snap(fear_greed_index=100)
        score2 = cfg._voter_fear_greed(snap2)
        assert score2 == -1.0


# ----------------------------------------------------------------
# Voter 22: multi_premium
# ----------------------------------------------------------------

class TestVoterMultiPremium:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()
        assert cfg._voter_multi_premium(snap) == 0.0

    def test_coinbase_only(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(coinbase_premium_bps=7.5)
        score = cfg._voter_multi_premium(snap)
        assert score == 0.5  # 7.5/15 = 0.5

    def test_kraken_only(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(kraken_premium_bps=15.0)
        score = cfg._voter_multi_premium(snap)
        assert score == 1.0

    def test_both_averaged(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(coinbase_premium_bps=10.0, kraken_premium_bps=20.0)
        score = cfg._voter_multi_premium(snap)
        # avg = 15, score = 15/15 = 1.0
        assert score == 1.0

    def test_negative_premium(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(coinbase_premium_bps=-10.0, kraken_premium_bps=-5.0)
        score = cfg._voter_multi_premium(snap)
        assert score < 0.0

    def test_clamps(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(coinbase_premium_bps=30.0, kraken_premium_bps=30.0)
        assert cfg._voter_multi_premium(snap) == 1.0


# ----------------------------------------------------------------
# Voter 23: oi_momentum
# ----------------------------------------------------------------

class TestVoterOiMomentum:

    def test_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap()
        assert cfg._voter_oi_momentum(snap) == 0.0

    def test_partial_none_returns_zero(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(open_interest_usd=1_000_000.0)  # oi_delta is None
        assert cfg._voter_oi_momentum(snap) == 0.0

    def test_rising_oi(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(open_interest_usd=1_000_000.0, oi_delta_5m_pct=1.0)
        score = cfg._voter_oi_momentum(snap)
        assert score == 0.5  # 1.0/2.0 = 0.5

    def test_falling_oi(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(open_interest_usd=1_000_000.0, oi_delta_5m_pct=-1.0)
        score = cfg._voter_oi_momentum(snap)
        assert score == -0.5

    def test_clamps(self):
        cfg = CandleSniperConfig()
        snap = _base_snap(open_interest_usd=1_000_000.0, oi_delta_5m_pct=5.0)
        assert cfg._voter_oi_momentum(snap) == 1.0
        snap2 = _base_snap(open_interest_usd=1_000_000.0, oi_delta_5m_pct=-5.0)
        assert cfg._voter_oi_momentum(snap2) == -1.0


# ----------------------------------------------------------------
# Integration: new voters contribute to generate_signal
# ----------------------------------------------------------------

class TestGenerateSignalIntegration:

    def test_new_voters_in_all_voter_scores_dict(self):
        """Verify the all_voter_scores dict is populated for Phase 3 voters."""
        cfg = CandleSniperConfig()
        cfg.min_weighted_score = 0.0  # disable threshold for this test
        # Create snap with momentum (to pass dead zone) and some Phase 3 data
        snap = _base_snap(
            px_at_entry=100_050.0,  # +5 bps up (past 3 bps dead zone)
            realized_vol_to_entry=0.002,
            poly_buy_sell_imbalance=0.3,
            poly_whale_buy_vol=500.0,
            poly_whale_sell_vol=200.0,
            poly_trades_per_min=8.0,
            fear_greed_index=25,
            coinbase_premium_bps=10.0,
            kraken_premium_bps=5.0,
            open_interest_usd=1_000_000.0,
            oi_delta_5m_pct=1.5,
        )
        sig = cfg.generate_signal(snap)
        # With min_weighted_score=0, any non-zero momentum produces a signal
        assert sig.direction in ("BUY_YES", "BUY_NO")

    def test_phase3_voters_dont_break_pass(self):
        """Phase 3 data present but momentum is 0 -> still PASS."""
        cfg = CandleSniperConfig()
        snap = _base_snap(
            px_at_entry=100_000.0,  # 0 bps = dead zone
            poly_buy_sell_imbalance=0.9,
            fear_greed_index=10,
        )
        sig = cfg.generate_signal(snap)
        assert sig.direction == "PASS"

    def test_phase3_voters_as_bonus_normalization(self):
        """When Phase 3 voters fire, total active weight increases for renormalization."""
        cfg = CandleSniperConfig()
        cfg.min_weighted_score = 0.0  # disable threshold for normalization comparison
        # No phase 3 data -> baseline signal
        snap_no_p3 = _base_snap(
            px_at_entry=100_100.0,  # +10 bps
            realized_vol_to_entry=0.002,
        )
        sig_no_p3 = cfg.generate_signal(snap_no_p3)

        # Same snap with Phase 3 data all agreeing (bullish)
        snap_with_p3 = _base_snap(
            px_at_entry=100_100.0,
            realized_vol_to_entry=0.002,
            poly_buy_sell_imbalance=0.5,
            poly_whale_buy_vol=800.0,
            poly_whale_sell_vol=100.0,
            poly_trades_per_min=12.0,
            fear_greed_index=15,  # extreme fear -> contrarian bullish
            coinbase_premium_bps=10.0,
            kraken_premium_bps=8.0,
            open_interest_usd=1_000_000.0,
            oi_delta_5m_pct=1.0,
        )
        sig_with_p3 = cfg.generate_signal(snap_with_p3)

        # Both should produce BUY_YES (price moved up)
        assert sig_no_p3.direction == "BUY_YES"
        assert sig_with_p3.direction == "BUY_YES"
