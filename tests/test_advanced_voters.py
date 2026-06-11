"""Tests for CandleSniperConfig advanced signal voters (24-34)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from polybot.research.challenger_strategies import CandleSniperConfig


def _make_snap(**overrides):
    """Build a minimal DecisionSnapshot-like object for voter testing."""
    defaults = {
        "px_open": 100.0,
        "px_at_entry": 100.05,
        "realized_vol_to_entry": 0.001,
        "ewma_vol_to_entry": None,
        "poly_spread_cents": 2.0,
        "range_position_at_entry": 0.5,
        "px_range_bps_to_entry": 10.0,
        "market_id": "test",
        "slug": "test-slug",
        "book_imbalance": None,
        "book_pressure_velocity": None,
        "taker_buy_volume": None,
        "taker_sell_volume": None,
        "heikin_ashi_body_pct": None,
        "heikin_ashi_direction": None,
        "kurtosis_5m": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture
def sniper():
    return CandleSniperConfig()


# ------------------------------------------------------------------
# 1. Each voter returns 0.0 when its field is None
# ------------------------------------------------------------------

class TestAllReturnZeroOnNone:
    """Every advanced voter returns 0.0 when its input field is absent."""

    def test_futures_basis_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_futures_basis(snap) == 0.0

    def test_cross_breadth_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_cross_breadth(snap) == 0.0

    def test_vpin_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_vpin(snap) == 0.0

    def test_spread_velocity_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_spread_velocity(snap) == 0.0

    def test_vwap_deviation_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_vwap_deviation(snap) == 0.0

    def test_deribit_dvol_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_deribit_dvol(snap) == 0.0

    def test_deribit_skew_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_deribit_skew(snap) == 0.0

    def test_ibit_gex_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_ibit_gex(snap) == 0.0

    def test_liq_proximity_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_liq_proximity(snap) == 0.0

    def test_mempool_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_mempool(snap) == 0.0

    def test_oi_accel_none(self, sniper):
        snap = _make_snap()
        assert sniper._voter_oi_accel(snap) == 0.0


# ------------------------------------------------------------------
# 2. Futures basis: negative for positive basis (contrarian)
# ------------------------------------------------------------------

class TestFuturesBasis:
    def test_positive_basis_returns_negative(self, sniper):
        """Positive basis = crowded longs = contrarian bearish = negative score."""
        snap = _make_snap(futures_basis_bps=10.0)
        score = sniper._voter_futures_basis(snap)
        assert score < 0.0
        assert score == pytest.approx(-0.5, abs=0.001)

    def test_negative_basis_returns_positive(self, sniper):
        """Negative basis = backwardation = contrarian bullish = positive score."""
        snap = _make_snap(futures_basis_bps=-20.0)
        score = sniper._voter_futures_basis(snap)
        assert score == pytest.approx(1.0, abs=0.001)

    def test_clamped_at_extremes(self, sniper):
        snap = _make_snap(futures_basis_bps=100.0)
        assert sniper._voter_futures_basis(snap) == -1.0
        snap = _make_snap(futures_basis_bps=-100.0)
        assert sniper._voter_futures_basis(snap) == 1.0


# ------------------------------------------------------------------
# 3. Cross breadth: +1.0 for breadth=6
# ------------------------------------------------------------------

class TestCrossBreadth:
    def test_breadth_6_returns_plus_one(self, sniper):
        snap = _make_snap(cross_asset_breadth=6)
        assert sniper._voter_cross_breadth(snap) == pytest.approx(1.0)

    def test_breadth_0_returns_minus_one(self, sniper):
        snap = _make_snap(cross_asset_breadth=0)
        assert sniper._voter_cross_breadth(snap) == pytest.approx(-1.0)

    def test_breadth_3_returns_zero(self, sniper):
        snap = _make_snap(cross_asset_breadth=3)
        assert sniper._voter_cross_breadth(snap) == pytest.approx(0.0)


# ------------------------------------------------------------------
# 4. VPIN: 0.0 for VPIN < 0.3, 1.0 for VPIN >= 0.7
# ------------------------------------------------------------------

class TestVPIN:
    def test_low_vpin_returns_zero(self, sniper):
        snap = _make_snap(vpin=0.2)
        assert sniper._voter_vpin(snap) == 0.0

    def test_exactly_0_3_returns_zero(self, sniper):
        snap = _make_snap(vpin=0.3)
        assert sniper._voter_vpin(snap) == 0.0

    def test_high_vpin_returns_one(self, sniper):
        snap = _make_snap(vpin=0.7)
        assert sniper._voter_vpin(snap) == pytest.approx(1.0)

    def test_very_high_vpin_clamped(self, sniper):
        snap = _make_snap(vpin=0.9)
        assert sniper._voter_vpin(snap) == 1.0

    def test_mid_vpin(self, sniper):
        snap = _make_snap(vpin=0.5)
        assert sniper._voter_vpin(snap) == pytest.approx(0.5, abs=0.01)


# ------------------------------------------------------------------
# 5. IBIT GEX: positive for negative GEX (momentum-friendly)
# ------------------------------------------------------------------

class TestIBITGex:
    def test_negative_gex_returns_positive(self, sniper):
        """Negative GEX = momentum-friendly = positive score."""
        snap = _make_snap(ibit_gex=-500_000_000.0)
        score = sniper._voter_ibit_gex(snap)
        assert score > 0.0
        assert score == pytest.approx(0.5, abs=0.001)

    def test_positive_gex_returns_negative(self, sniper):
        """Positive GEX = mean-reversion regime = negative for momentum bot."""
        snap = _make_snap(ibit_gex=1_000_000_000.0)
        score = sniper._voter_ibit_gex(snap)
        assert score == pytest.approx(-1.0, abs=0.001)

    def test_zero_gex_returns_zero(self, sniper):
        snap = _make_snap(ibit_gex=0.0)
        assert sniper._voter_ibit_gex(snap) == 0.0


# ------------------------------------------------------------------
# Additional voter-specific tests
# ------------------------------------------------------------------

class TestSpreadVelocity:
    def test_tightening_positive(self, sniper):
        """Negative velocity (tightening spread) = positive score."""
        snap = _make_snap(spread_velocity_cps=-0.05)
        assert sniper._voter_spread_velocity(snap) == pytest.approx(1.0)

    def test_widening_negative(self, sniper):
        snap = _make_snap(spread_velocity_cps=0.05)
        assert sniper._voter_spread_velocity(snap) == pytest.approx(-1.0)


class TestVWAPDeviation:
    def test_positive_deviation(self, sniper):
        snap = _make_snap(vwap_deviation_bps=10.0)
        assert sniper._voter_vwap_deviation(snap) == pytest.approx(1.0)

    def test_negative_deviation(self, sniper):
        snap = _make_snap(vwap_deviation_bps=-5.0)
        assert sniper._voter_vwap_deviation(snap) == pytest.approx(-0.5, abs=0.01)


class TestDeribitDvol:
    def test_high_dvol(self, sniper):
        snap = _make_snap(deribit_dvol=90.0)
        assert sniper._voter_deribit_dvol(snap) == pytest.approx(1.0)

    def test_low_dvol(self, sniper):
        snap = _make_snap(deribit_dvol=40.0)
        assert sniper._voter_deribit_dvol(snap) == 0.0


class TestDeribitSkew:
    def test_positive_skew_bullish(self, sniper):
        snap = _make_snap(deribit_put_call_skew=10.0)
        assert sniper._voter_deribit_skew(snap) == pytest.approx(1.0)

    def test_negative_skew_bearish(self, sniper):
        snap = _make_snap(deribit_put_call_skew=-5.0)
        assert sniper._voter_deribit_skew(snap) == pytest.approx(-0.5, abs=0.01)


class TestLiqProximity:
    def test_safe_returns_zero(self, sniper):
        snap = _make_snap(liq_proximity_pct=6.0)
        assert sniper._voter_liq_proximity(snap) == 0.0

    def test_close_returns_negative(self, sniper):
        snap = _make_snap(liq_proximity_pct=2.0)
        assert sniper._voter_liq_proximity(snap) == pytest.approx(-1.0)


class TestMempool:
    def test_moderate_activity(self, sniper):
        snap = _make_snap(mempool_tx_count=25000)
        assert sniper._voter_mempool(snap) == pytest.approx(0.5, abs=0.01)

    def test_extreme_congestion_zero(self, sniper):
        snap = _make_snap(mempool_tx_count=90000)
        assert sniper._voter_mempool(snap) == 0.0

    def test_zero_txs(self, sniper):
        snap = _make_snap(mempool_tx_count=0)
        assert sniper._voter_mempool(snap) == 0.0


class TestOIAccel:
    def test_positive_acceleration(self, sniper):
        snap = _make_snap(oi_acceleration=0.5)
        assert sniper._voter_oi_accel(snap) == pytest.approx(1.0)

    def test_negative_acceleration(self, sniper):
        snap = _make_snap(oi_acceleration=-0.25)
        assert sniper._voter_oi_accel(snap) == pytest.approx(-0.5, abs=0.01)


# ------------------------------------------------------------------
# Weight fields exist and are wired in _gather_base_weights
# ------------------------------------------------------------------

class TestWeightIntegration:
    def test_all_advanced_weights_in_gather(self, sniper):
        """All 11 advanced voter weights appear in _gather_base_weights."""
        bw = sniper._gather_base_weights()
        for name in [
            "futures_basis", "cross_breadth", "vpin",
            "spread_velocity", "vwap_deviation", "deribit_dvol",
            "deribit_skew", "ibit_gex", "liq_proximity",
            "mempool", "oi_accel",
        ]:
            assert name in bw, f"{name} missing from _gather_base_weights"

    def test_total_weight_count(self, sniper):
        """_gather_base_weights returns 39 entries (all voters)."""
        bw = sniper._gather_base_weights()
        assert len(bw) == 39
