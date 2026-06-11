"""Tests for Kelly-criterion position sizer for binary options."""
from __future__ import annotations

import pytest

from polybot.research.position_sizer import (
    ASSET_MULTIPLIERS,
    HOUR_MULTIPLIERS,
    PositionSizer,
    SizeResult,
)


@pytest.fixture
def sizer() -> PositionSizer:
    return PositionSizer(bankroll=1000.0)


# ── Kelly math ──────────────────────────────────────────────────────


class TestKellyMath:
    """Core Kelly formula: f* = (b*p - q) / b, then quarter-Kelly cap."""

    def test_accuracy_060_price_050(self, sizer: PositionSizer) -> None:
        """accuracy=0.60, price=0.50 -> b=1.0, f*=0.20, quarter=0.05.

        bankroll*0.05 = $50, but max_kelly_raw=0.15 does NOT bind here
        (0.05 < 0.15), so size = 1000*0.05 = $50.
        Then clamped by max_size_usd=50 -> $50.
        """
        r = sizer.compute_size(estimated_accuracy=0.60, market_price=0.50)
        assert r.method == "kelly"
        assert r.kelly_fraction == pytest.approx(0.05, abs=1e-4)
        assert r.size_usd == pytest.approx(50.0, abs=0.01)

    def test_accuracy_055_price_050(self, sizer: PositionSizer) -> None:
        """accuracy=0.55, price=0.50 -> b=1.0, f*=0.10, quarter=0.025.

        bankroll*0.025 = $25.
        """
        r = sizer.compute_size(estimated_accuracy=0.55, market_price=0.50)
        assert r.method == "kelly"
        assert r.kelly_fraction == pytest.approx(0.025, abs=1e-4)
        assert r.size_usd == pytest.approx(25.0, abs=0.01)
        assert r.size_shares == pytest.approx(50.0, abs=0.01)  # 25/0.50

    def test_accuracy_065_price_030(self, sizer: PositionSizer) -> None:
        """accuracy=0.65, price=0.30 -> b=2.333, f*=0.50, quarter=0.125.

        0.125 < max_kelly_raw(0.15), so kelly_capped = 0.125.
        bankroll*0.125 = $125 -> clamped to max_size_usd=$50.
        """
        r = sizer.compute_size(estimated_accuracy=0.65, market_price=0.30)
        assert r.method == "kelly"
        assert r.kelly_fraction == pytest.approx(0.125, abs=1e-3)
        assert r.size_usd == 50.0  # clamped to max

    def test_negative_ev_returns_no_edge(self, sizer: PositionSizer) -> None:
        """accuracy=0.40, price=0.50 -> f*=-0.20 -> kelly_capped=0.0.

        No edge means no trade: size_usd=0.0, method="no_edge".
        """
        r = sizer.compute_size(estimated_accuracy=0.40, market_price=0.50)
        assert r.method == "no_edge"
        assert r.kelly_fraction == 0.0
        assert r.size_usd == 0.0
        assert r.size_shares == 0.0

    def test_max_kelly_raw_cap(self, sizer: PositionSizer) -> None:
        """Very high accuracy should be capped at max_kelly_raw=0.15."""
        r = sizer.compute_size(estimated_accuracy=0.90, market_price=0.50)
        assert r.kelly_fraction <= 0.15
        assert r.size_usd <= 50.0


# ── Multipliers ─────────────────────────────────────────────────────


class TestMultipliers:
    def test_regime_mult_halves_size(self, sizer: PositionSizer) -> None:
        base = sizer.compute_size(estimated_accuracy=0.55, market_price=0.50)
        halved = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, regime_sizing_mult=0.5
        )
        assert halved.size_usd == pytest.approx(base.size_usd * 0.5, abs=0.01)
        assert halved.regime_mult == 0.5

    def test_asset_mult_doge(self, sizer: PositionSizer) -> None:
        base = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="btc"
        )
        doge = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="doge"
        )
        # DOGE mult=1.10, BTC mult=1.00
        assert doge.asset_mult == 1.10
        assert doge.size_usd == pytest.approx(base.size_usd * 1.10, abs=0.01)

    def test_asset_mult_bnb(self, sizer: PositionSizer) -> None:
        base = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="btc"
        )
        bnb = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="bnb"
        )
        assert bnb.asset_mult == 0.70
        assert bnb.size_usd == pytest.approx(base.size_usd * 0.70, abs=0.01)

    def test_hour_mult_22(self, sizer: PositionSizer) -> None:
        base = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=12
        )
        h22 = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=22
        )
        assert h22.hour_mult == 1.30
        assert h22.size_usd == pytest.approx(base.size_usd * 1.30, abs=0.01)

    def test_hour_mult_20(self, sizer: PositionSizer) -> None:
        base = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=12
        )
        h20 = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=20
        )
        assert h20.hour_mult == 0.50
        assert h20.size_usd == pytest.approx(base.size_usd * 0.50, abs=0.01)

    def test_unknown_asset_defaults_to_1(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="ada"
        )
        assert r.asset_mult == 1.0

    def test_unknown_hour_defaults_to_1(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=15
        )
        assert r.hour_mult == 1.0

    def test_utc_hour_none_skips_hour_mult(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, utc_hour=None
        )
        assert r.hour_mult == 1.0


# ── Bounds ──────────────────────────────────────────────────────────


class TestBounds:
    def test_no_edge_returns_zero(self) -> None:
        """Negative EV returns zero size, not min_size."""
        sizer = PositionSizer(min_size_usd=3.00)
        r = sizer.compute_size(estimated_accuracy=0.40, market_price=0.50)
        assert r.size_usd == 0.0
        assert r.method == "no_edge"

    def test_max_size_clamp(self) -> None:
        """High accuracy + high multipliers capped at max_size."""
        sizer = PositionSizer(max_size_usd=30.0)
        r = sizer.compute_size(
            estimated_accuracy=0.80, market_price=0.50, asset="doge", utc_hour=22
        )
        assert r.size_usd == 30.0

    def test_market_price_clamped_to_range(self, sizer: PositionSizer) -> None:
        """Extreme prices are clamped to [0.01, 0.99]."""
        r_low = sizer.compute_size(estimated_accuracy=0.55, market_price=0.001)
        r_high = sizer.compute_size(estimated_accuracy=0.55, market_price=1.50)
        assert r_low.method == "kelly"
        # price=1.50 clamped to 0.99 -> b=0.0101, with accuracy=0.55
        # Kelly is negative at near-even odds with low edge -> no_edge
        assert r_high.method == "no_edge"
        # Should not error or produce inf/nan
        assert r_low.size_usd >= sizer.min_size_usd
        assert r_high.size_usd == 0.0


# ── Fallback ────────────────────────────────────────────────────────


class TestFallback:
    def test_none_accuracy_uses_fallback(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(estimated_accuracy=None, market_price=0.50)
        assert r.method == "fallback_fixed"
        assert r.kelly_fraction == 0.0
        # base = $5 * 1.0 * 1.0 * 1.0 * 1.0 = $5
        assert r.size_usd == 5.0

    def test_zero_accuracy_uses_fallback(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(estimated_accuracy=0.0, market_price=0.50)
        assert r.method == "fallback_fixed"

    def test_accuracy_1_capped_to_99_uses_kelly(self, sizer: PositionSizer) -> None:
        """accuracy=1.0 is capped to 0.99 and goes through Kelly, not fallback."""
        r = sizer.compute_size(estimated_accuracy=1.0, market_price=0.50)
        assert r.method == "kelly"
        assert r.kelly_fraction > 0  # 0.99 accuracy has strong edge

    def test_negative_accuracy_uses_fallback(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(estimated_accuracy=-0.5, market_price=0.50)
        assert r.method == "fallback_fixed"

    def test_fallback_with_multipliers(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(
            estimated_accuracy=None,
            market_price=0.50,
            regime_sizing_mult=0.5,
            asset="doge",
            utc_hour=22,
            confidence=0.8,
        )
        assert r.method == "fallback_fixed"
        # base = 5.0 * 0.5 * 1.10 * 1.30 * 0.8 = 2.86
        expected = 5.0 * 0.5 * 1.10 * 1.30 * 0.8
        assert r.size_usd == pytest.approx(round(expected, 2), abs=0.01)


# ── Confidence ──────────────────────────────────────────────────────


class TestConfidence:
    def test_confidence_half_halves_size(self, sizer: PositionSizer) -> None:
        full = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, confidence=1.0
        )
        half = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, confidence=0.5
        )
        assert half.size_usd == pytest.approx(full.size_usd * 0.5, abs=0.01)

    def test_confidence_above_1_capped(self, sizer: PositionSizer) -> None:
        full = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, confidence=1.0
        )
        over = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, confidence=1.5
        )
        # confidence is capped at 1.0 inside compute_size
        assert over.size_usd == full.size_usd


# ── Serialization ───────────────────────────────────────────────────


class TestSerialization:
    def test_to_dict_keys(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(estimated_accuracy=0.55, market_price=0.50)
        d = r.to_dict()
        expected_keys = {
            "size_usd",
            "size_shares",
            "kelly_fraction",
            "regime_mult",
            "asset_mult",
            "hour_mult",
            "method",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_values_rounded(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(
            estimated_accuracy=0.55, market_price=0.50, asset="doge", utc_hour=21
        )
        d = r.to_dict()
        assert isinstance(d["size_usd"], float)
        assert isinstance(d["kelly_fraction"], float)
        assert isinstance(d["method"], str)
        assert d["method"] in ("kelly", "fallback_fixed", "no_edge")

    def test_frozen_dataclass(self, sizer: PositionSizer) -> None:
        r = sizer.compute_size(estimated_accuracy=0.55, market_price=0.50)
        with pytest.raises(AttributeError):
            r.size_usd = 999.0  # type: ignore[misc]


# ── Lookup table sanity ─────────────────────────────────────────────


class TestLookupTables:
    def test_asset_multipliers_complete(self) -> None:
        """All expected assets present."""
        for asset in ("doge", "sol", "bnb", "eth", "btc", "xrp"):
            assert asset in ASSET_MULTIPLIERS

    def test_hour_multipliers_sane(self) -> None:
        """All values positive."""
        for h, m in HOUR_MULTIPLIERS.items():
            assert 0 <= h <= 23
            assert m > 0
