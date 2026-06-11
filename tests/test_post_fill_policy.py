"""Tests for the rule-based post-fill action policy."""
from __future__ import annotations

from polybot.costs import dynamic_taker_fee_rate
from polybot.research.post_fill_policy import FillContext, PolicyParams, decide


def _ctx(**overrides: float | str | bool | None) -> FillContext:
    base = {
        "direction": "BUY_YES",
        "fill_price": 0.50,
        "fair_value": 0.55,
        "posterior_after_fill": 0.53,
        "post_fill_edge": 0.01,
        "adversely_selected": False,
        "seconds_resting": 30.0,
        "poly_mid_at_fill": 0.50,
        "spread_cents_at_fill": 2.0,
        "depth_imbalance_at_fill": 0.1,
        "binance_move_since_entry_bps": 5.0,
        "post_fill_move_5s_bps": None,
        "post_fill_move_15s_bps": None,
        "post_fill_move_30s_bps": None,
    }
    base.update(overrides)
    return FillContext(**base)


def test_hold_when_edge_positive() -> None:
    """Positive post-fill edge -> hold."""
    action = decide(_ctx(post_fill_edge=0.02, post_fill_move_30s_bps=-30.0), PolicyParams())

    assert action.action == "hold"


def test_scratch_when_edge_deeply_negative() -> None:
    """Edge < -0.02 -> scratch."""
    action = decide(_ctx(post_fill_edge=-0.05, post_fill_move_30s_bps=-30.0), PolicyParams())

    assert action.action == "scratch"


def test_scratch_blocked_when_fee_exceeds_benefit() -> None:
    """Edge is negative but taker fee > expected savings -> hold."""
    action = decide(
        _ctx(post_fill_edge=-0.017, post_fill_move_30s_bps=-30.0),
        PolicyParams(scratch_edge_threshold=-0.015),
    )

    assert action.action == "hold"
    assert "taker exit cost" in action.reason


def test_tighten_when_edge_slightly_negative() -> None:
    """Edge between scratch and zero -> tighten."""
    action = decide(_ctx(post_fill_edge=-0.005, post_fill_move_30s_bps=-15.0), PolicyParams())

    assert action.action == "tighten_exit"
    assert action.exit_price is not None


def test_scratch_with_confirming_markout() -> None:
    """Negative edge + negative 30s markout -> scratch."""
    params = PolicyParams(scratch_requires_both=True)
    action = decide(_ctx(post_fill_edge=-0.04, post_fill_move_30s_bps=-25.0), params)

    assert action.action == "scratch"


def test_hold_when_markout_contradicts_edge() -> None:
    """Negative edge but positive markout -> hold (markout override)."""
    action = decide(_ctx(post_fill_edge=-0.04, post_fill_move_30s_bps=12.0), PolicyParams())

    assert action.action == "hold"
    assert "contradicts" in action.reason


def test_fast_fill_adverse_scratch() -> None:
    """Fill in < 5s + adversely_selected -> scratch immediately."""
    action = decide(
        _ctx(
            post_fill_edge=-0.04,
            adversely_selected=True,
            seconds_resting=1.0,
        ),
        PolicyParams(),
    )

    assert action.action == "scratch"
    assert action.urgency == 1.0


def test_slow_fill_not_adverse() -> None:
    """Fill in > 60s + positive edge -> hold."""
    action = decide(
        _ctx(
            post_fill_edge=0.02,
            adversely_selected=False,
            seconds_resting=70.0,
        ),
        PolicyParams(),
    )

    assert action.action == "hold"


def test_scratch_exit_price_accounts_for_fee() -> None:
    """Exit price suggestion includes taker fee buffer."""
    action = decide(
        _ctx(
            post_fill_edge=-0.04,
            adversely_selected=True,
            seconds_resting=1.0,
        ),
        PolicyParams(),
    )

    expected = round(0.50 - (0.50 * dynamic_taker_fee_rate(0.50)) - 0.001, 4)
    assert action.exit_price == expected


def test_midpoint_scratch_threshold_uses_fee_per_share() -> None:
    """At p=0.50, scratch math should use the actual fee per share, not the raw rate."""
    action = decide(
        _ctx(
            fill_price=0.50,
            post_fill_edge=-0.021,
            post_fill_move_30s_bps=-30.0,
        ),
        PolicyParams(),
    )

    assert action.action == "scratch"


def test_low_price_scratch_threshold_relaxes_with_lower_fee() -> None:
    """At p=0.10, lower taker fees should allow scratches that clear the true per-share cost."""
    action = decide(
        _ctx(
            fill_price=0.10,
            poly_mid_at_fill=0.10,
            post_fill_edge=-0.011,
            post_fill_move_30s_bps=-30.0,
        ),
        PolicyParams(scratch_edge_threshold=-0.01),
    )

    assert action.action == "scratch"


def test_no_action_before_min_seconds() -> None:
    """If markouts not yet available, default to hold."""
    action = decide(
        _ctx(
            post_fill_edge=-0.05,
            adversely_selected=True,
            seconds_resting=10.0,
        ),
        PolicyParams(),
    )

    assert action.action == "hold"


def test_direction_agnostic() -> None:
    """Same edge/markout produces same action for BUY_YES and BUY_NO."""
    yes_action = decide(_ctx(post_fill_edge=-0.04, post_fill_move_30s_bps=-25.0), PolicyParams())
    no_action = decide(
        _ctx(
            direction="BUY_NO",
            fill_price=0.50,
            post_fill_edge=-0.04,
            post_fill_move_30s_bps=-25.0,
        ),
        PolicyParams(),
    )

    assert yes_action.action == "scratch"
    assert no_action.action == "scratch"


def test_all_none_markouts_defaults_hold() -> None:
    """When no markout data yet, conservative hold."""
    action = decide(_ctx(post_fill_edge=-0.03), PolicyParams())

    assert action.action == "hold"
