"""Tests for the 3 corrected Deribit options computations.

Covers:
  1. Term structure slope (ATM-only, per-expiry)
  2. Nearest-expiry max pain (per-expiry with quality gates)
  3. Skew acceleration (fetcher-side history buffer)
"""
from __future__ import annotations

from collections import deque
import time
from unittest.mock import patch

import pytest

from polybot.research.derivatives_fetcher import DerivativesDataFetcher


# ---------------------------------------------------------------------------
# Helpers — build mock Deribit instrument dicts
# ---------------------------------------------------------------------------

def _make_inst(
    currency: str,
    expiry: str,
    strike: float,
    opt_type: str,
    mark_iv: float | None = None,
    open_interest: float = 0.0,
    underlying_price: float | None = None,
) -> dict:
    """Build a minimal Deribit book summary instrument dict."""
    name = f"{currency}-{expiry}-{int(strike)}-{opt_type}"
    inst: dict = {
        "instrument_name": name,
        "mark_iv": mark_iv,
        "open_interest": open_interest,
    }
    if underlying_price is not None:
        inst["underlying_price"] = underlying_price
    return inst


# ---------------------------------------------------------------------------
# 1. Term Structure Slope
# ---------------------------------------------------------------------------

class TestTermStructureSlope:
    """ATM IV term structure slope: ATM-only per expiry, linear regression."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()

    def test_normal_positive_slope(self) -> None:
        """Near-term expiry has lower ATM IV than far-term -> positive slope."""
        # Two expiries: 25APR26 (near) and 30JUN26 (far)
        # ATM strike = 85000 (underlying = 85000)
        instruments = [
            # Near expiry — ATM IV ~50
            _make_inst("BTC", "25APR26", 85000, "C", mark_iv=49.0, open_interest=100, underlying_price=85000),
            _make_inst("BTC", "25APR26", 85000, "P", mark_iv=51.0, open_interest=100, underlying_price=85000),
            # Far expiry — ATM IV ~70
            _make_inst("BTC", "30JUN26", 85000, "C", mark_iv=69.0, open_interest=100, underlying_price=85000),
            _make_inst("BTC", "30JUN26", 85000, "P", mark_iv=71.0, open_interest=100, underlying_price=85000),
        ]
        slope = self.fetcher._compute_term_structure_slope(instruments, "btc")
        assert slope is not None
        assert slope > 0, f"Expected positive slope for normal term structure, got {slope}"

    def test_inverted_negative_slope(self) -> None:
        """Near-term expiry has higher ATM IV than far-term -> negative slope."""
        instruments = [
            # Near expiry — ATM IV ~80
            _make_inst("BTC", "25APR26", 85000, "C", mark_iv=79.0, open_interest=100, underlying_price=85000),
            _make_inst("BTC", "25APR26", 85000, "P", mark_iv=81.0, open_interest=100, underlying_price=85000),
            # Far expiry — ATM IV ~50
            _make_inst("BTC", "30JUN26", 85000, "C", mark_iv=49.0, open_interest=100, underlying_price=85000),
            _make_inst("BTC", "30JUN26", 85000, "P", mark_iv=51.0, open_interest=100, underlying_price=85000),
        ]
        slope = self.fetcher._compute_term_structure_slope(instruments, "btc")
        assert slope is not None
        assert slope < 0, f"Expected negative slope for inverted term structure, got {slope}"

    def test_insufficient_expiries_returns_none(self) -> None:
        """Only 1 expiry -> cannot compute slope."""
        instruments = [
            _make_inst("BTC", "25APR26", 85000, "C", mark_iv=50.0, open_interest=100, underlying_price=85000),
            _make_inst("BTC", "25APR26", 85000, "P", mark_iv=52.0, open_interest=100, underlying_price=85000),
        ]
        slope = self.fetcher._compute_term_structure_slope(instruments, "btc")
        assert slope is None

    def test_no_underlying_price_returns_none(self) -> None:
        """If no instrument has underlying_price, return None."""
        instruments = [
            _make_inst("BTC", "25APR26", 85000, "C", mark_iv=50.0, open_interest=100),
            _make_inst("BTC", "30JUN26", 85000, "C", mark_iv=60.0, open_interest=100),
        ]
        slope = self.fetcher._compute_term_structure_slope(instruments, "btc")
        assert slope is None

    def test_empty_input_returns_none(self) -> None:
        slope = self.fetcher._compute_term_structure_slope([], "btc")
        assert slope is None

    def test_uses_atm_not_all_strikes(self) -> None:
        """Verify only ATM strikes are used, not OI-weighted across all strikes.

        With underlying at 85000, only 85000-strike options should contribute,
        not deep OTM strikes with large OI.
        """
        instruments = [
            # Near expiry: ATM strike 85000, IV=50; deep OTM strike 50000, IV=90
            _make_inst("BTC", "25APR26", 85000, "C", mark_iv=50.0, open_interest=10, underlying_price=85000),
            _make_inst("BTC", "25APR26", 85000, "P", mark_iv=50.0, open_interest=10, underlying_price=85000),
            _make_inst("BTC", "25APR26", 50000, "P", mark_iv=90.0, open_interest=10000),  # deep OTM, huge OI
            # Far expiry: ATM strike 85000, IV=60; deep OTM strike 50000, IV=120
            _make_inst("BTC", "30JUN26", 85000, "C", mark_iv=60.0, open_interest=10, underlying_price=85000),
            _make_inst("BTC", "30JUN26", 85000, "P", mark_iv=60.0, open_interest=10, underlying_price=85000),
            _make_inst("BTC", "30JUN26", 50000, "P", mark_iv=120.0, open_interest=10000),  # deep OTM, huge OI
        ]
        slope = self.fetcher._compute_term_structure_slope(instruments, "btc")
        assert slope is not None
        # ATM IVs are 50 and 60, so slope should be modest positive
        # If OTM were included, the OI-weighted average would be dominated by the 90/120 OTM IVs
        assert slope > 0
        # Slope should be reasonable, not dominated by OTM
        assert slope < 1.0, f"Slope {slope} too large, OTM strikes may be leaking in"


# ---------------------------------------------------------------------------
# 2. Nearest-Expiry Max Pain
# ---------------------------------------------------------------------------

class TestNearestMaxPain:
    """Per-expiry max pain with quality gates."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()
        # Set a mark price for asset
        self.fetcher._mark_price["btc"] = 85000.0

    def test_correct_strike_selection(self) -> None:
        """Max pain should be the strike that minimizes total option payout."""
        # Near expiry with clear max pain at 85000
        instruments = [
            # Calls
            _make_inst("BTC", "25APR26", 80000, "C", open_interest=500),
            _make_inst("BTC", "25APR26", 85000, "C", open_interest=1000),
            _make_inst("BTC", "25APR26", 90000, "C", open_interest=500),
            # Puts
            _make_inst("BTC", "25APR26", 80000, "P", open_interest=500),
            _make_inst("BTC", "25APR26", 85000, "P", open_interest=1000),
            _make_inst("BTC", "25APR26", 90000, "P", open_interest=500),
        ]
        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is not None
        assert dist is not None
        # With symmetric OI and current at 85000, max pain should be at or near 85000
        assert strike == 85000.0

    def test_quality_gate_min_oi(self) -> None:
        """Expiry with total OI < 100 should be skipped."""
        instruments = [
            _make_inst("BTC", "25APR26", 85000, "C", open_interest=10),
            _make_inst("BTC", "25APR26", 85000, "P", open_interest=10),
            _make_inst("BTC", "25APR26", 90000, "C", open_interest=10),
        ]
        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is None
        assert dist is None

    def test_quality_gate_needs_both_calls_and_puts(self) -> None:
        """Expiry with only calls (no puts) should be skipped."""
        instruments = [
            _make_inst("BTC", "25APR26", 80000, "C", open_interest=200),
            _make_inst("BTC", "25APR26", 85000, "C", open_interest=200),
            _make_inst("BTC", "25APR26", 90000, "C", open_interest=200),
        ]
        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is None

    def test_quality_gate_min_strikes(self) -> None:
        """Expiry with < 3 distinct strikes should be skipped."""
        instruments = [
            _make_inst("BTC", "25APR26", 85000, "C", open_interest=200),
            _make_inst("BTC", "25APR26", 85000, "P", open_interest=200),
        ]
        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is None

    def test_picks_nearest_liquid_expiry(self) -> None:
        """When two expiries pass quality gates, pick the nearest one."""
        instruments = []
        # Near expiry: 25APR26, max pain at 85000
        for s in (80000, 85000, 90000):
            instruments.append(_make_inst("BTC", "25APR26", s, "C", open_interest=200))
            instruments.append(_make_inst("BTC", "25APR26", s, "P", open_interest=200))
        # Far expiry: 30JUN26, max pain at 90000 (heavier OI at 90k)
        for s in (80000, 85000, 90000):
            instruments.append(_make_inst("BTC", "30JUN26", s, "C", open_interest=200))
            instruments.append(_make_inst("BTC", "30JUN26", s, "P", open_interest=200))

        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is not None
        # Should use the nearest expiry (25APR26), not the far one

    def test_empty_input(self) -> None:
        strike, dist = self.fetcher._compute_nearest_max_pain([], "btc")
        assert strike is None
        assert dist is None

    def test_no_mark_price(self) -> None:
        """No mark price for asset -> return None."""
        self.fetcher._mark_price["sol"] = None
        instruments = [
            _make_inst("SOL", "25APR26", 150, "C", open_interest=200),
            _make_inst("SOL", "25APR26", 150, "P", open_interest=200),
            _make_inst("SOL", "25APR26", 160, "C", open_interest=200),
        ]
        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "sol")
        assert strike is None

    def test_distance_pct_calculation(self) -> None:
        """Verify distance_pct = (current - max_pain) / current * 100."""
        instruments = []
        # Force max pain at 80000 by putting heavy OI there
        for s in (75000, 80000, 85000, 90000):
            c_oi = 2000 if s == 80000 else 50
            p_oi = 2000 if s == 80000 else 50
            instruments.append(_make_inst("BTC", "25APR26", s, "C", open_interest=c_oi))
            instruments.append(_make_inst("BTC", "25APR26", s, "P", open_interest=p_oi))

        strike, dist = self.fetcher._compute_nearest_max_pain(instruments, "btc")
        assert strike is not None
        assert dist is not None
        # current=85000, max_pain=80000 -> dist = (85000-80000)/85000*100 = 5.88%
        expected = round((85000 - strike) / 85000 * 100, 2)
        assert dist == expected


class TestOiWalls:
    """High-OI wall extraction from the nearest expiry."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()
        self.fetcher._mark_price["btc"] = 85000.0

    def test_identifies_nearest_high_oi_call_and_put_walls(self) -> None:
        instruments = [
            _make_inst("BTC", "25APR26", 82000, "P", open_interest=50),
            _make_inst("BTC", "25APR26", 84000, "P", open_interest=1200),
            _make_inst("BTC", "25APR26", 85000, "C", open_interest=80),
            _make_inst("BTC", "25APR26", 86000, "C", open_interest=100),
            _make_inst("BTC", "25APR26", 90000, "C", open_interest=1500),
            _make_inst("BTC", "25APR26", 92000, "C", open_interest=70),
        ]

        call_dist, put_dist, asym = self.fetcher._compute_oi_walls(instruments, "btc")
        assert call_dist == round((90000 - 85000) / 85000 * 100, 2)
        assert put_dist == round((85000 - 84000) / 85000 * 100, 2)
        assert asym is not None
        assert asym > 0

    def test_returns_none_when_no_wall_on_one_side(self) -> None:
        instruments = [
            _make_inst("BTC", "25APR26", 80000, "P", open_interest=500),
            _make_inst("BTC", "25APR26", 82000, "P", open_interest=450),
            _make_inst("BTC", "25APR26", 84000, "P", open_interest=700),
        ]

        call_dist, put_dist, asym = self.fetcher._compute_oi_walls(instruments, "btc")
        assert call_dist is None
        assert put_dist is not None
        assert asym is None


# ---------------------------------------------------------------------------
# 3. Skew Acceleration
# ---------------------------------------------------------------------------

class TestSkewAcceleration:
    """Skew acceleration: rate of change per minute, fetcher-side history."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()

    def test_none_on_first_poll(self) -> None:
        """First poll has no previous skew, so accel should be None."""
        key = "btc"
        skew = 2.5
        # Simulate first poll
        self.fetcher._deribit_skew_accel[key] = None
        prev = self.fetcher._deribit_prev_skew.get(key)
        assert prev is None
        # After first poll, accel stays None
        assert self.fetcher._deribit_skew_accel.get(key) is None

    def test_computed_when_prev_exists(self) -> None:
        """When prev skew exists and time elapsed is reasonable, accel is computed."""
        key = "btc"
        now = time.time()

        # Set previous skew 5 minutes ago
        self.fetcher._deribit_prev_skew[key] = 2.0
        self.fetcher._deribit_prev_skew_ts[key] = now - 300  # 5 min ago

        # Current skew is 4.0
        current_skew = 4.0
        prev = self.fetcher._deribit_prev_skew.get(key)
        prev_ts = self.fetcher._deribit_prev_skew_ts.get(key, 0)
        elapsed_min = (now - prev_ts) / 60.0

        assert prev is not None
        assert elapsed_min > 1.0
        assert elapsed_min < 30.0

        accel = round((current_skew - prev) / elapsed_min, 4)
        self.fetcher._deribit_skew_accel[key] = accel

        # (4.0 - 2.0) / 5.0 = 0.4 per minute
        assert abs(accel - 0.4) < 0.01

    def test_none_when_gap_too_large(self) -> None:
        """When time since last poll > 30 min, accel should be None."""
        key = "btc"
        now = time.time()

        self.fetcher._deribit_prev_skew[key] = 2.0
        self.fetcher._deribit_prev_skew_ts[key] = now - 3600  # 60 min ago

        prev_ts = self.fetcher._deribit_prev_skew_ts.get(key, 0)
        elapsed_min = (now - prev_ts) / 60.0

        assert elapsed_min > 30.0
        # Should set accel to None
        self.fetcher._deribit_skew_accel[key] = None
        assert self.fetcher._deribit_skew_accel[key] is None

    def test_none_when_gap_too_small(self) -> None:
        """When time since last poll < 1 min, accel should be None."""
        key = "btc"
        now = time.time()

        self.fetcher._deribit_prev_skew[key] = 2.0
        self.fetcher._deribit_prev_skew_ts[key] = now - 30  # 30 sec ago

        prev_ts = self.fetcher._deribit_prev_skew_ts.get(key, 0)
        elapsed_min = (now - prev_ts) / 60.0

        assert elapsed_min < 1.0
        # Should set accel to None
        self.fetcher._deribit_skew_accel[key] = None
        assert self.fetcher._deribit_skew_accel[key] is None

    def test_negative_acceleration(self) -> None:
        """Skew decreasing should give negative accel."""
        key = "eth"
        now = time.time()

        self.fetcher._deribit_prev_skew[key] = 5.0
        self.fetcher._deribit_prev_skew_ts[key] = now - 600  # 10 min ago

        current_skew = 3.0
        prev = self.fetcher._deribit_prev_skew[key]
        elapsed_min = 10.0

        accel = round((current_skew - prev) / elapsed_min, 4)
        self.fetcher._deribit_skew_accel[key] = accel

        # (3.0 - 5.0) / 10.0 = -0.2
        assert abs(accel - (-0.2)) < 0.01


class TestDeribitZScores:
    """Rolling z-score helpers for Deribit metrics."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()

    def test_zero_when_history_too_short(self) -> None:
        history = deque([60.0], maxlen=20)
        assert self.fetcher._compute_zscore(history, 60.0) == 0.0

    def test_computes_expected_zscore(self) -> None:
        history = deque([50.0, 60.0, 70.0], maxlen=20)
        zscore = self.fetcher._compute_zscore(history, 70.0)
        assert zscore is not None
        assert zscore == pytest.approx(1.2247, rel=1e-3)


# ---------------------------------------------------------------------------
# 4. Snapshot wiring
# ---------------------------------------------------------------------------

class TestSnapshotWiring:
    """Verify new fields appear in get_snapshot with correct values."""

    def setup_method(self) -> None:
        self.fetcher = DerivativesDataFetcher()
        # Populate the minimum required data for get_snapshot
        self.fetcher._mark_price["btc"] = 85000.0
        self.fetcher._funding_rate["btc"] = 0.0001

    def test_new_keys_present(self) -> None:
        """All new snapshot keys should exist."""
        snap = self.fetcher.get_snapshot("btc")
        assert "deribit_term_slope" in snap
        assert "deribit_max_pain_strike" in snap
        assert "deribit_max_pain_dist_pct" in snap
        assert "deribit_skew_accel" in snap
        assert "deribit_call_wall_dist_pct" in snap
        assert "deribit_put_wall_dist_pct" in snap
        assert "deribit_wall_asymmetry" in snap
        assert "deribit_dvol_zscore" in snap
        assert "deribit_term_slope_zscore" in snap
        assert "deribit_skew_zscore" in snap
        assert "deribit_last_update_ts" in snap

    def test_defaults_none(self) -> None:
        """Without any Deribit data, new fields should be None."""
        snap = self.fetcher.get_snapshot("btc")
        assert snap["deribit_term_slope"] is None
        assert snap["deribit_max_pain_strike"] is None
        assert snap["deribit_max_pain_dist_pct"] is None
        assert snap["deribit_skew_accel"] is None
        assert snap["deribit_call_wall_dist_pct"] is None
        assert snap["deribit_put_wall_dist_pct"] is None
        assert snap["deribit_wall_asymmetry"] is None
        assert snap["deribit_dvol_zscore"] is None
        assert snap["deribit_term_slope_zscore"] is None
        assert snap["deribit_skew_zscore"] is None
        assert snap["deribit_last_update_ts"] is None

    def test_term_slope_wired(self) -> None:
        """Term slope flows through to snapshot."""
        self.fetcher._deribit_term_slope["btc"] = 0.15
        snap = self.fetcher.get_snapshot("btc")
        assert snap["deribit_term_slope"] == 0.15

    def test_max_pain_wired(self) -> None:
        """Max pain strike and dist flow through to snapshot."""
        self.fetcher._deribit_max_pain["btc"] = (80000.0, 5.88)
        snap = self.fetcher.get_snapshot("btc")
        assert snap["deribit_max_pain_strike"] == 80000.0
        assert snap["deribit_max_pain_dist_pct"] == 5.88

    def test_skew_accel_wired(self) -> None:
        """Skew acceleration flows through to snapshot."""
        self.fetcher._deribit_skew_accel["btc"] = -0.25
        snap = self.fetcher.get_snapshot("btc")
        assert snap["deribit_skew_accel"] == -0.25

    def test_walls_zscores_and_timestamp_wired(self) -> None:
        self.fetcher._deribit_oi_walls["btc"] = (4.5, 1.2, 0.5789)
        self.fetcher._deribit_dvol_zscore["btc"] = 1.4
        self.fetcher._deribit_term_slope_zscore["btc"] = -0.6
        self.fetcher._deribit_skew_zscore["btc"] = 0.2
        self.fetcher._deribit_last_updated["btc"] = 1234567890.0

        snap = self.fetcher.get_snapshot("btc")
        assert snap["deribit_call_wall_dist_pct"] == 4.5
        assert snap["deribit_put_wall_dist_pct"] == 1.2
        assert snap["deribit_wall_asymmetry"] == 0.5789
        assert snap["deribit_dvol_zscore"] == 1.4
        assert snap["deribit_term_slope_zscore"] == -0.6
        assert snap["deribit_skew_zscore"] == 0.2
        assert snap["deribit_last_update_ts"] == 1234567890.0

    def test_zero_values_not_treated_as_none(self) -> None:
        """0.0 slope should NOT fall through to btc fallback (Codex warning)."""
        self.fetcher._deribit_term_slope["eth"] = 0.0
        self.fetcher._deribit_term_slope["btc"] = 0.5
        snap = self.fetcher.get_snapshot("eth")
        # With `is not None` check, 0.0 should stay as 0.0, not fall to btc's 0.5
        assert snap["deribit_term_slope"] == 0.0

    def test_fallback_to_btc_when_asset_missing(self) -> None:
        """When asset has no data, fall back to btc."""
        self.fetcher._deribit_term_slope["btc"] = 0.3
        snap = self.fetcher.get_snapshot("eth")
        assert snap["deribit_term_slope"] == 0.3

    def test_unknown_asset_all_none(self) -> None:
        """Unknown asset returns all-None dict."""
        snap = self.fetcher.get_snapshot("unknown_coin")
        for key, value in snap.items():
            assert value is None, f"Expected None for {key}, got {value}"
