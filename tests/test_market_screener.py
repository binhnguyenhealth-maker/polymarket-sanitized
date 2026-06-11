"""Tests for the market screener scoring and ranking logic."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure the scripts directory is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from market_screener import (
    DEAD_MARKET_VOLUME_THRESHOLD,
    DEEP_BOOK_THRESHOLD,
    RESOLUTION_PENALTY_OVER_H,
    RESOLUTION_PENALTY_UNDER_H,
    RESOLUTION_SWEET_HIGH_H,
    RESOLUTION_SWEET_LOW_H,
    MarketInfo,
    assign_recommendation,
    compute_mm_score,
)


def _make_market(**overrides: object) -> MarketInfo:
    """Helper to create a MarketInfo with sensible defaults."""
    defaults = dict(
        market_id="test-id",
        condition_id="cond-id",
        question="Will X happen?",
        slug="will-x-happen",
        token_id="tok-yes",
        no_token_id="tok-no",
        volume_24h=10_000.0,
        end_date_iso="2026-03-25T00:00:00Z",
        hours_to_resolution=96.0,  # in sweet spot
        tick_size=0.01,
        neg_risk=False,
        best_bid=0.48,
        best_ask=0.52,
        spread=0.04,
        bid_depth_best=500.0,
        ask_depth_best=500.0,
        bid_levels=5,
        ask_levels=5,
    )
    defaults.update(overrides)
    return MarketInfo(**defaults)  # type: ignore[arg-type]


class TestScoreFormula:
    """test_score_formula — wide spread + high volume + thin book = high score."""

    def test_wide_spread_high_volume_thin_book_scores_high(self) -> None:
        high = _make_market(spread=0.05, volume_24h=50_000, bid_depth_best=100, ask_depth_best=100)
        low = _make_market(spread=0.01, volume_24h=5_000, bid_depth_best=5000, ask_depth_best=5000)

        score_high = compute_mm_score(high)
        score_low = compute_mm_score(low)

        assert score_high > score_low, f"Expected {score_high} > {score_low}"
        assert score_high > 0

    def test_zero_spread_gives_zero_score(self) -> None:
        m = _make_market(spread=0.0)
        assert compute_mm_score(m) == 0.0

    def test_score_increases_with_volume(self) -> None:
        low_vol = _make_market(volume_24h=5_000)
        high_vol = _make_market(volume_24h=50_000)

        assert compute_mm_score(high_vol) > compute_mm_score(low_vol)

    def test_score_decreases_with_depth(self) -> None:
        thin = _make_market(bid_depth_best=100, ask_depth_best=100)
        thick = _make_market(bid_depth_best=10_000, ask_depth_best=10_000)

        assert compute_mm_score(thin) > compute_mm_score(thick)


class TestDeadMarketPenalty:
    """test_score_penalizes_dead_markets — volume < $1000 = low score."""

    def test_dead_market_heavily_penalized(self) -> None:
        dead = _make_market(volume_24h=500)
        alive = _make_market(volume_24h=5_000)

        score_dead = compute_mm_score(dead)
        score_alive = compute_mm_score(alive)

        assert score_dead < score_alive
        # The 0.1 multiplier should make it dramatically lower
        assert score_dead < score_alive * 0.2

    def test_volume_at_threshold_not_penalized(self) -> None:
        at_threshold = _make_market(volume_24h=DEAD_MARKET_VOLUME_THRESHOLD)
        below_threshold = _make_market(volume_24h=DEAD_MARKET_VOLUME_THRESHOLD - 1)

        assert compute_mm_score(at_threshold) > compute_mm_score(below_threshold)


class TestDeepBookPenalty:
    """test_score_penalizes_deep_books — 50K+ depth = low score."""

    def test_deep_bid_book_penalized(self) -> None:
        deep = _make_market(bid_depth_best=60_000, ask_depth_best=1_000)
        normal = _make_market(bid_depth_best=1_000, ask_depth_best=1_000)

        score_deep = compute_mm_score(deep)
        score_normal = compute_mm_score(normal)

        assert score_deep < score_normal

    def test_deep_ask_book_penalized(self) -> None:
        deep = _make_market(bid_depth_best=1_000, ask_depth_best=60_000)
        normal = _make_market(bid_depth_best=1_000, ask_depth_best=1_000)

        assert compute_mm_score(deep) < compute_mm_score(normal)

    def test_both_sides_deep_penalized(self) -> None:
        deep = _make_market(bid_depth_best=55_000, ask_depth_best=55_000)
        normal = _make_market(bid_depth_best=500, ask_depth_best=500)

        assert compute_mm_score(deep) < compute_mm_score(normal)

    def test_just_under_threshold_not_penalized(self) -> None:
        under = _make_market(bid_depth_best=49_999, ask_depth_best=49_999)
        over = _make_market(bid_depth_best=50_001, ask_depth_best=49_999)

        assert compute_mm_score(under) > compute_mm_score(over)


class TestResolutionBonus:
    """test_resolution_bonus — 48-168h gets bonus vs < 24h or > 720h."""

    def test_sweet_spot_beats_too_soon(self) -> None:
        sweet = _make_market(hours_to_resolution=96.0)
        too_soon = _make_market(hours_to_resolution=12.0)

        assert compute_mm_score(sweet) > compute_mm_score(too_soon)

    def test_sweet_spot_beats_too_far(self) -> None:
        sweet = _make_market(hours_to_resolution=96.0)
        too_far = _make_market(hours_to_resolution=1000.0)

        assert compute_mm_score(sweet) > compute_mm_score(too_far)

    def test_sweet_spot_gets_1_5x_bonus(self) -> None:
        """Markets at boundary should get exactly the sweet spot multiplier."""
        sweet = _make_market(hours_to_resolution=RESOLUTION_SWEET_LOW_H)
        neutral = _make_market(hours_to_resolution=30.0)  # between 24 and 48 = no special modifier

        score_sweet = compute_mm_score(sweet)
        score_neutral = compute_mm_score(neutral)

        # Sweet spot gets 1.5x, neutral gets 1.0x
        assert score_sweet == pytest.approx(score_neutral * 1.5, rel=0.01)

    def test_under_24h_gets_0_5x_penalty(self) -> None:
        under = _make_market(hours_to_resolution=10.0)
        neutral = _make_market(hours_to_resolution=30.0)

        score_under = compute_mm_score(under)
        score_neutral = compute_mm_score(neutral)

        assert score_under == pytest.approx(score_neutral * 0.5, rel=0.01)

    def test_over_720h_gets_0_7x_penalty(self) -> None:
        over = _make_market(hours_to_resolution=800.0)
        neutral = _make_market(hours_to_resolution=30.0)

        score_over = compute_mm_score(over)
        score_neutral = compute_mm_score(neutral)

        assert score_over == pytest.approx(score_neutral * 0.7, rel=0.01)


class TestTickSizeBonus:
    """Fine tick-size markets get a bonus."""

    def test_fine_tick_bonus(self) -> None:
        fine = _make_market(tick_size=0.001)
        normal = _make_market(tick_size=0.01)

        assert compute_mm_score(fine) > compute_mm_score(normal)

    def test_fine_tick_is_1_3x(self) -> None:
        fine = _make_market(tick_size=0.001)
        normal = _make_market(tick_size=0.01)

        assert compute_mm_score(fine) == pytest.approx(compute_mm_score(normal) * 1.3, rel=0.01)


class TestRankingOrder:
    """test_ranking_order — markets sorted by score descending."""

    def test_markets_sorted_descending(self) -> None:
        markets = [
            _make_market(market_id="low", spread=0.01, volume_24h=2_000, bid_depth_best=5000, ask_depth_best=5000),
            _make_market(market_id="high", spread=0.05, volume_24h=50_000, bid_depth_best=100, ask_depth_best=100),
            _make_market(market_id="mid", spread=0.03, volume_24h=10_000, bid_depth_best=500, ask_depth_best=500),
        ]

        for m in markets:
            m.mm_score = compute_mm_score(m)

        markets.sort(key=lambda m: -m.mm_score)

        assert markets[0].market_id == "high"
        assert markets[-1].market_id == "low"
        # Verify descending
        for i in range(len(markets) - 1):
            assert markets[i].mm_score >= markets[i + 1].mm_score

    def test_all_equal_scores_stable(self) -> None:
        """Markets with equal parameters should have equal scores."""
        m1 = _make_market(market_id="a")
        m2 = _make_market(market_id="b")
        m3 = _make_market(market_id="c")

        assert compute_mm_score(m1) == compute_mm_score(m2) == compute_mm_score(m3)


class TestRecommendation:
    """Test the recommendation assignment."""

    def test_strong_buy(self) -> None:
        assert assign_recommendation(100.0, 1) == "STRONG BUY"

    def test_buy(self) -> None:
        assert assign_recommendation(25.0, 10) == "BUY"

    def test_watch(self) -> None:
        assert assign_recommendation(15.0, 20) == "WATCH"

    def test_skip(self) -> None:
        assert assign_recommendation(5.0, 50) == "SKIP"

    def test_high_score_low_rank_still_buy(self) -> None:
        # rank 6+ with score > 50 doesn't get STRONG BUY, gets BUY
        assert assign_recommendation(55.0, 6) == "BUY"
