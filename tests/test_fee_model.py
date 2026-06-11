from __future__ import annotations

import pytest

from polybot.config import Settings
from polybot.costs import (
    CostModel,
    dynamic_taker_fee_rate,
    maker_rebate_rate,
    net_maker_cost,
)
from polybot.domain import Action, Lane, MarketSnapshot


def _make_snapshot(
    *,
    lane: Lane,
    best_bid: float = 0.49,
    best_ask: float = 0.50,
    spread: float = 0.01,
) -> MarketSnapshot:
    yes_price = (best_bid + best_ask) / 2.0
    return MarketSnapshot(
        market_id="test",
        condition_id="cond",
        token_id="tok",
        question="Test?",
        slug="test",
        outcome="Yes",
        lane=lane,
        yes_price=yes_price,
        no_price=1.0 - yes_price,
        best_bid=best_bid,
        best_ask=best_ask,
        spread=spread,
        volume_24h=10_000.0,
        liquidity=1_000.0,
        hours_to_resolution=24.0,
    )


def test_dynamic_taker_fee_rate_supports_all_fee_tiers() -> None:
    assert dynamic_taker_fee_rate(0.50, lane=Lane.FAST) == pytest.approx(0.018)
    assert dynamic_taker_fee_rate(0.50, lane=Lane.SPORT) == pytest.approx(0.0075)
    assert dynamic_taker_fee_rate(0.50, fee_tier="event") == pytest.approx(0.01)


def test_maker_rebate_rates_match_lane() -> None:
    assert maker_rebate_rate(Lane.FAST) == pytest.approx(0.20)
    assert maker_rebate_rate(Lane.SPORT) == pytest.approx(0.25)
    assert maker_rebate_rate(Lane.EVENT) == pytest.approx(0.25)


def test_net_maker_cost_for_fast_crossing_entry_and_resting_exit() -> None:
    assert net_maker_cost(0.50, 0.50, Lane.FAST, entry_is_taker=True) == pytest.approx(0.0072)


@pytest.mark.parametrize(
    ("entry_is_taker", "exit_is_taker", "expected"),
    [
        (False, False, -0.0036),
        (True, False, 0.0072),
        (False, True, 0.0072),
        (True, True, 0.018),
    ],
)
def test_net_maker_cost_covers_all_fast_entry_exit_combinations(
    entry_is_taker: bool,
    exit_is_taker: bool,
    expected: float,
) -> None:
    assert net_maker_cost(
        0.50,
        0.50,
        Lane.FAST,
        entry_is_taker=entry_is_taker,
        exit_is_taker=exit_is_taker,
    ) == pytest.approx(expected)


def test_net_maker_cost_for_sport_resting_both_legs() -> None:
    assert net_maker_cost(0.50, 0.50, Lane.SPORT) == pytest.approx(-0.001875)


def test_net_maker_cost_for_event_lane_reflects_spread_capture_and_rebates() -> None:
    # spread_cost = 0.49 - 0.51 = -0.02, plus maker rebates on both legs
    assert net_maker_cost(0.49, 0.51, Lane.EVENT) == pytest.approx(-0.022499)


def test_cost_model_estimate_uses_sport_fee_tier() -> None:
    settings = Settings()
    model = CostModel(settings)
    snap = _make_snapshot(lane=Lane.SPORT, best_ask=0.50)

    cost = model.estimate(snap, Action.BUY_YES, gross_edge=0.10)

    assert cost.expected_fee == pytest.approx(0.00375)


def test_lane_for_question_classifies_sports_keywords() -> None:
    assert Settings.lane_for_question("Will Duke win the NCAAB tournament?") == Lane.SPORT
    assert Settings.lane_for_question("Will Juventus win Serie A this week?") == Lane.SPORT
