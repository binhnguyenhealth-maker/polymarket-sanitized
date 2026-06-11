"""Tests for the cost model and dynamic fee calculation."""
from __future__ import annotations

import pytest

from polybot.config import Settings
from polybot.costs import CostModel, dynamic_taker_fee_rate, estimate_maker_round_trip_fee, get_market_fee_params
from polybot.domain import Action, CostEstimate, Lane, MarketSnapshot


def _make_snapshot(
    *,
    yes_price: float = 0.50,
    best_bid: float = 0.49,
    best_ask: float = 0.51,
    spread: float = 0.02,
    lane: Lane = Lane.FAST,
    volume_24h: float = 10_000.0,
) -> MarketSnapshot:
    return MarketSnapshot(
        market_id="test",
        condition_id="cond",
        token_id="tok",
        question="Test?",
        slug="test",
        outcome="Yes",
        lane=lane,
        yes_price=yes_price,
        no_price=1 - yes_price,
        best_bid=best_bid,
        best_ask=best_ask,
        spread=spread,
        volume_24h=volume_24h,
        liquidity=1000.0,
        hours_to_resolution=24.0,
    )


class TestDynamicTakerFeeRate:
    """Tests for the Polymarket dynamic taker fee formula."""

    @pytest.mark.parametrize(
        ("price", "expected_rate", "expected_fee_per_share"),
        [
            (0.01, 0.0007128, 7.128e-06),
            (0.10, 0.00648, 0.000648),
            (0.20, 0.01152, 0.002304),
            (0.50, 0.018, 0.009),
            (0.80, 0.01152, 0.009216),
            (0.90, 0.00648, 0.005832),
            (0.99, 0.0007128, 0.00070567200),
        ],
    )
    def test_fee_curve_matches_expected_table(self, price: float, expected_rate: float, expected_fee_per_share: float) -> None:
        rate = dynamic_taker_fee_rate(price)
        assert rate == pytest.approx(expected_rate)
        assert price * rate == pytest.approx(expected_fee_per_share)

    def test_midpoint_fee(self) -> None:
        """Fee at p=0.50 should be ~1.80%."""
        rate = dynamic_taker_fee_rate(0.50)
        assert abs(rate - 0.018) < 1e-6

    def test_exact_zero_price_returns_zero_fee(self) -> None:
        assert dynamic_taker_fee_rate(0.0) == 0.0

    def test_exact_one_price_returns_zero_fee(self) -> None:
        assert dynamic_taker_fee_rate(1.0) == 0.0

    def test_extreme_low_price(self) -> None:
        """Fee at extreme low price should be near zero."""
        rate = dynamic_taker_fee_rate(0.01)
        assert rate < 0.001  # very small

    def test_extreme_high_price(self) -> None:
        """Fee at extreme high price should be near zero."""
        rate = dynamic_taker_fee_rate(0.99)
        assert rate < 0.001

    def test_symmetric(self) -> None:
        """Fee should be symmetric: f(p) == f(1-p)."""
        assert abs(dynamic_taker_fee_rate(0.30) - dynamic_taker_fee_rate(0.70)) < 1e-10

    def test_clamping_below_zero(self) -> None:
        """Prices below 0 get clamped to 0.01."""
        rate = dynamic_taker_fee_rate(-0.5)
        expected = dynamic_taker_fee_rate(0.01)
        assert abs(rate - expected) < 1e-10

    def test_clamping_above_one(self) -> None:
        """Prices above 1 get clamped to 0.99."""
        rate = dynamic_taker_fee_rate(1.5)
        expected = dynamic_taker_fee_rate(0.99)
        assert abs(rate - expected) < 1e-10

    def test_custom_fee_rate(self) -> None:
        """Custom fee_rate parameter is used."""
        rate = dynamic_taker_fee_rate(0.50, fee_rate=0.50)
        assert abs(rate - 0.125) < 1e-6  # 0.50 * 0.50 * 0.50 = 0.125

    def test_custom_exponent(self) -> None:
        """Custom exponent changes the curve shape."""
        rate_exp1 = dynamic_taker_fee_rate(0.50, exponent=1)
        rate_exp2 = dynamic_taker_fee_rate(0.50, exponent=2)
        assert rate_exp1 > rate_exp2  # lower exponent = higher fee at midpoint

    def test_invalid_lane_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported fee tier"):
            dynamic_taker_fee_rate(0.50, lane="invalid")


class TestCostModel:
    """Tests for CostModel.estimate() and should_trade()."""

    def test_crypto_market_has_fees(self) -> None:
        """Crypto (FAST lane) markets should have non-zero fees."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot(lane=Lane.FAST)
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert cost.expected_fee > 0

    def test_event_market_has_fees(self) -> None:
        """EVENT lane markets now have non-zero fees (rate=0.04)."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot(lane=Lane.EVENT)
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert cost.expected_fee > 0.0

    def test_buy_yes_uses_ask_for_entry(self) -> None:
        """BUY_YES entry price should be best_ask."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot(best_ask=0.60, lane=Lane.FAST)
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        # Fee is based on entry_price=0.60
        expected_fee = 0.60 * dynamic_taker_fee_rate(0.60)
        assert abs(cost.expected_fee - expected_fee) < 1e-10

    def test_buy_no_uses_complement_of_bid(self) -> None:
        """BUY_NO entry price should be 1 - best_bid."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot(best_bid=0.40, lane=Lane.FAST)
        cost = model.estimate(snap, Action.BUY_NO, gross_edge=0.10)
        entry_price = 1.0 - 0.40  # = 0.60
        expected_fee = entry_price * dynamic_taker_fee_rate(entry_price)
        assert abs(cost.expected_fee - expected_fee) < 1e-10

    def test_slippage_is_positive(self) -> None:
        """Slippage should always be positive."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot(spread=0.01)
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert cost.slippage > 0

    def test_slippage_minimum_floor(self) -> None:
        """Slippage should have a minimum floor of 0.0005."""
        settings = Settings(slippage_spread_factor=0.5)
        model = CostModel(settings)
        snap = _make_snapshot(spread=0.0001)  # tiny spread
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert cost.slippage >= 0.0005

    def test_net_edge_equals_gross_minus_cost(self) -> None:
        """Net edge should be gross_edge - total_cost."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot()
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert abs(cost.net_edge - (cost.gross_edge - cost.total_cost)) < 1e-10

    def test_total_cost_components(self) -> None:
        """Total cost = fee + slippage + safety_margin."""
        settings = Settings()
        model = CostModel(settings)
        snap = _make_snapshot()
        cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)
        assert abs(cost.total_cost - (cost.expected_fee + cost.slippage + cost.safety_margin)) < 1e-10

    def test_should_trade_positive_edge(self) -> None:
        """should_trade returns True when net_edge > 0."""
        cost = CostEstimate(
            expected_fee=0.01,
            slippage=0.005,
            safety_margin=0.0005,
            total_cost=0.0155,
            gross_edge=0.10,
            net_edge=0.0845,
        )
        assert CostModel.should_trade(cost)

    def test_should_trade_negative_edge(self) -> None:
        """should_trade returns False when net_edge <= 0."""
        cost = CostEstimate(
            expected_fee=0.05,
            slippage=0.03,
            safety_margin=0.01,
            total_cost=0.09,
            gross_edge=0.05,
            net_edge=-0.04,
        )
        assert not CostModel.should_trade(cost)

    def test_should_trade_zero_edge(self) -> None:
        """should_trade returns False when net_edge is exactly 0."""
        cost = CostEstimate(
            expected_fee=0.05,
            slippage=0.03,
            safety_margin=0.02,
            total_cost=0.10,
            gross_edge=0.10,
            net_edge=0.0,
        )
        assert not CostModel.should_trade(cost)


class TestEstimateMakerRoundTripFee:
    """Tests for the maker round-trip fee estimation helper."""

    def test_crypto_lane_at_midpoint(self) -> None:
        """Crypto lane (fee_rate=0.25, exp=2) at price=0.50."""
        # taker_fee_rate = 0.25 * (0.50 * 0.50)^2 = 0.015625
        result = estimate_maker_round_trip_fee(0.50, 1.0, 0.25, 2)
        assert abs(result - 0.015625) < 1e-7

    def test_matches_dynamic_fee_rate_at_midpoint(self) -> None:
        result = estimate_maker_round_trip_fee(0.50, 100.0, 0.072, 1)
        assert result == pytest.approx(dynamic_taker_fee_rate(0.50))

    def test_sports_lane_at_midpoint(self) -> None:
        """Sports lane (fee_rate=0.0175, exp=1) at price=0.50."""
        # taker_fee_rate = 0.0175 * (0.50 * 0.50)^1 = 0.004375
        result = estimate_maker_round_trip_fee(0.50, 1.0, 0.0175, 1)
        assert abs(result - 0.004375) < 1e-7

    def test_event_lane_zero_fee(self) -> None:
        """Event markets (fee_rate=0) return 0."""
        result = estimate_maker_round_trip_fee(0.50, 1.0, 0.0, 0)
        assert result == 0.0

    def test_edge_price_zero(self) -> None:
        """Price=0 returns 0 (boundary protection)."""
        result = estimate_maker_round_trip_fee(0.0, 1.0, 0.25, 2)
        assert result == 0.0

    def test_edge_price_one(self) -> None:
        """Price=1.0 returns 0 (boundary protection)."""
        result = estimate_maker_round_trip_fee(1.0, 1.0, 0.25, 2)
        assert result == 0.0

    def test_negative_fee_rate(self) -> None:
        """Negative fee rate returns 0."""
        result = estimate_maker_round_trip_fee(0.50, 1.0, -0.1, 2)
        assert result == 0.0

    def test_price_near_extreme_low(self) -> None:
        """Fee is very small at extreme prices."""
        result = estimate_maker_round_trip_fee(0.05, 1.0, 0.25, 2)
        assert result > 0.0
        assert result < 0.001  # much smaller than at midpoint

    def test_fee_is_symmetric_around_midpoint(self) -> None:
        """The quoted break-even fee uses the symmetric curve from the taker model."""
        fee_30 = estimate_maker_round_trip_fee(0.30, 1.0, 0.25, 2)
        fee_70 = estimate_maker_round_trip_fee(0.70, 1.0, 0.25, 2)
        assert fee_70 == pytest.approx(fee_30)
        assert fee_30 > 0.0
        assert fee_70 > 0.0


class TestGetMarketFeeParams:
    """Tests for extracting fee parameters from market metadata.

    Returns `(fee_rate, fee_exponent, fee_source)` where fee_source is one
    of 'gamma', 'family_lane_fallback', 'unknown'.

    Per coordination/wave2_fee_semantics_patch_spec_2026-04-22.md §3 invariants:
      - Case A: explicit fee + lane     → explicit wins, fee_source='gamma'
      - Case B: explicit fee, no lane   → fee_source='gamma'
      - Case C: no fee, lane fallback   → fee_source='family_lane_fallback'
      - Case D: no fee, no lane         → (0.0, 0, 'unknown')

    The defect the patch fixes: explicit feeRate=0 with lane='event' used
    to silently return (0.04, 1) — the zero was clobbered by the `or` chain
    because `0 or 0.0` is falsy in Python. Assertions below lock the full
    triple as a tuple; asserting rate and source separately would not have
    caught the bug (the two facts decouple under the old implementation).
    """

    # ----- §5.1 Core four cases (the contract) -----

    def test_A_01_explicit_zero_fee_with_event_lane_preserves_zero(self) -> None:
        """T-A-01: explicit feeRate=0 wins over event lane fallback."""
        assert get_market_fee_params(
            {"feeRate": 0, "feeExponent": 1, "lane": "event"}
        ) == (0.0, 1, "gamma")

    def test_A_02_explicit_zero_fee_snake_case(self) -> None:
        """T-A-02: snake_case input path for explicit zero."""
        assert get_market_fee_params(
            {"fee_rate": 0, "fee_exponent": 1, "lane": "event"}
        ) == (0.0, 1, "gamma")

    def test_A_03_explicit_zero_float_with_sport_lane(self) -> None:
        """T-A-03: float zero + sport lane still yields explicit zero."""
        assert get_market_fee_params(
            {"feeRate": 0.0, "feeExponent": 1, "lane": "sport"}
        ) == (0.0, 1, "gamma")

    def test_A_04_string_zero_from_gamma_json(self) -> None:
        """T-A-04: Gamma sometimes returns fee as string '0'."""
        assert get_market_fee_params(
            {"feeRate": "0", "feeExponent": "1", "lane": "event"}
        ) == (0.0, 1, "gamma")

    def test_B_01_explicit_zero_without_lane(self) -> None:
        """T-B-01: explicit zero with no lane context; exponent preserved."""
        assert get_market_fee_params(
            {"feeRate": 0, "feeExponent": 1}
        ) == (0.0, 1, "gamma")

    def test_B_02_explicit_zero_no_exponent_defaults_to_zero(self) -> None:
        """T-B-02: explicit zero without exponent defaults exponent to 0
        (reserves linear-formula exponent=1 for fee_rate > 0)."""
        assert get_market_fee_params({"feeRate": 0}) == (0.0, 0, "gamma")

    def test_C_01_event_lane_fallback(self) -> None:
        """T-C-01: event lane → EVENT_FEE_RATE via family_lane_fallback."""
        assert get_market_fee_params(
            {"lane": "event"}
        ) == (0.04, 1, "family_lane_fallback")

    def test_C_02_sport_lane_fallback(self) -> None:
        """T-C-02: sport lane → SPORT_FEE_RATE via family_lane_fallback."""
        assert get_market_fee_params(
            {"lane": "sport"}
        ) == (0.03, 1, "family_lane_fallback")

    def test_C_03_fast_lane_fallback(self) -> None:
        """T-C-03: fast (crypto) lane → CRYPTO_FEE_RATE via family_lane_fallback."""
        assert get_market_fee_params(
            {"lane": "fast"}
        ) == (0.072, 1, "family_lane_fallback")

    def test_C_04_fee_tier_alias(self) -> None:
        """T-C-04: `fee_tier` is an accepted alias for `lane`."""
        assert get_market_fee_params(
            {"fee_tier": "event"}
        ) == (0.04, 1, "family_lane_fallback")

    def test_D_01_empty_dict_is_unknown(self) -> None:
        """T-D-01: empty dict → unambiguous unknown marker."""
        assert get_market_fee_params({}) == (0.0, 0, "unknown")

    def test_D_02_empty_lane_string_is_unknown(self) -> None:
        """T-D-02: explicit empty lane string does not engage fallback."""
        assert get_market_fee_params({"lane": ""}) == (0.0, 0, "unknown")

    # ----- §5.2 Regression lock (non-zero explicit) -----

    def test_E_01_explicit_nonzero_fee(self) -> None:
        """T-E-01: non-zero fee + exponent preserved; no lane context."""
        assert get_market_fee_params(
            {"fee_rate": 0.25, "fee_exponent": 2}
        ) == (0.25, 2, "gamma")

    def test_E_02_camel_case_explicit_nonzero(self) -> None:
        """T-E-02: camelCase keys preserved with non-zero fee."""
        assert get_market_fee_params(
            {"feeRate": 0.0175, "feeExponent": 1}
        ) == (0.0175, 1, "gamma")

    def test_E_03_explicit_nonzero_wins_over_lane(self) -> None:
        """T-E-03: explicit non-zero overrides lane fallback."""
        assert get_market_fee_params(
            {"feeRate": 0.072, "feeExponent": 1, "lane": "event"}
        ) == (0.072, 1, "gamma")

    # ----- §5.3 Error / coercion cases -----

    def test_F_01_malformed_fee_rate_is_gamma_origin(self) -> None:
        """T-F-01: malformed fee_rate falls back to 0 but keeps fee_source=
        'gamma' (the caller provided the field; it was just unparseable).
        Distinguishes 'Gamma sent garbage' from 'Gamma sent nothing'."""
        assert get_market_fee_params(
            {"fee_rate": "invalid"}
        ) == (0.0, 0, "gamma")

    def test_F_02_malformed_exponent_falls_back_to_linear(self) -> None:
        """T-F-02: malformed exponent with positive fee defaults to 1 (linear)."""
        assert get_market_fee_params(
            {"fee_rate": 0.04, "fee_exponent": "invalid"}
        ) == (0.04, 1, "gamma")

    def test_F_03_negative_fee_rate_raises(self) -> None:
        """T-F-03: negative fee rate is explicit error (observability)."""
        with pytest.raises(ValueError, match="[Nn]egative"):
            get_market_fee_params({"fee_rate": -0.01})

    def test_F_04_invalid_lane_is_unknown(self) -> None:
        """T-F-04: invalid lane string → caught ValueError → unknown."""
        assert get_market_fee_params(
            {"lane": "unknown_lane"}
        ) == (0.0, 0, "unknown")

    def test_F_05_none_is_treated_as_missing_not_zero(self) -> None:
        """T-F-05: feeRate=None routes to lane fallback, not explicit zero.
        Critical for Gamma JSON null vs absent-key distinction."""
        assert get_market_fee_params(
            {"feeRate": None, "lane": "event"}
        ) == (0.04, 1, "family_lane_fallback")

    # ----- Shape / enum invariants -----

    def test_returns_three_tuple(self) -> None:
        """Helper always returns exactly 3 values: (float, int, str)."""
        rate, exp, source = get_market_fee_params({"lane": "event"})
        assert isinstance(rate, float)
        assert isinstance(exp, int)
        assert isinstance(source, str)

    def test_fee_source_is_one_of_three_literals(self) -> None:
        """Only 'gamma', 'family_lane_fallback', 'unknown' are valid."""
        allowed = {"gamma", "family_lane_fallback", "unknown"}
        raws = [
            {"feeRate": 0.04},                          # gamma
            {"lane": "event"},                          # family_lane_fallback
            {},                                         # unknown
            {"feeRate": 0, "lane": "event"},            # gamma (explicit zero)
            {"lane": "nonexistent"},                    # unknown (bad lane)
        ]
        for raw in raws:
            _, _, source = get_market_fee_params(raw)
            assert source in allowed, f"Invalid fee_source {source!r} for {raw!r}"
