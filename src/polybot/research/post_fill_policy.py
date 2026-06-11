"""Rule-based post-fill action policy for maker-fill research."""
from __future__ import annotations

from dataclasses import dataclass

from polybot.costs import dynamic_taker_fee_rate


@dataclass(frozen=True)
class PostFillAction:
    """Recommended action after a maker fill."""

    action: str
    reason: str
    urgency: float
    exit_price: float | None


@dataclass(frozen=True)
class FillContext:
    """Inputs required for a deterministic post-fill action decision."""

    direction: str
    fill_price: float
    fair_value: float
    posterior_after_fill: float
    post_fill_edge: float
    adversely_selected: bool
    seconds_resting: float
    poly_mid_at_fill: float | None
    spread_cents_at_fill: float | None
    depth_imbalance_at_fill: float | None
    binance_move_since_entry_bps: float | None
    post_fill_move_5s_bps: float | None
    post_fill_move_15s_bps: float | None
    post_fill_move_30s_bps: float | None


@dataclass(frozen=True)
class PolicyParams:
    """Thresholds for the rule-based post-fill action policy."""

    scratch_edge_threshold: float = -0.02
    scratch_markout_threshold_bps: float = -20.0
    scratch_requires_both: bool = False
    tighten_edge_threshold: float = 0.0
    tighten_markout_threshold_bps: float = -10.0
    taker_fee_rate: float = 0.018  # crypto at p=0.50: 0.072 * 0.25 = 1.8%
    min_scratch_benefit: float = 0.01
    min_seconds_before_action: float = 5.0


def decide(ctx: FillContext, params: PolicyParams) -> PostFillAction:
    """Return a scratch/hold/tighten recommendation for a filled order."""

    exit_cost = _taker_exit_cost(ctx.fill_price, params)
    markout_bps = _latest_markout_bps(ctx)

    if (
        ctx.seconds_resting < params.min_seconds_before_action
        and ctx.adversely_selected
        and _scratch_is_worthwhile(ctx.post_fill_edge, exit_cost, params)
    ):
        return PostFillAction(
            action="scratch",
            reason="fast adverse fill suggests informed flow",
            urgency=1.0,
            exit_price=_suggest_exit_price(ctx, exit_cost, extra_buffer=0.001),
        )

    if markout_bps is None:
        return PostFillAction(
            action="hold",
            reason="waiting for post-fill markout data",
            urgency=0.0,
            exit_price=None,
        )

    if ctx.post_fill_edge < 0.0 and markout_bps > 0.0:
        return PostFillAction(
            action="hold",
            reason="positive markout contradicts the adverse edge",
            urgency=0.0,
            exit_price=None,
        )

    if ctx.post_fill_edge < params.scratch_edge_threshold:
        scratch_allowed = markout_bps <= params.scratch_markout_threshold_bps
        if not params.scratch_requires_both:
            scratch_allowed = scratch_allowed or markout_bps <= 0.0

        if scratch_allowed:
            if _scratch_is_worthwhile(ctx.post_fill_edge, exit_cost, params):
                return PostFillAction(
                    action="scratch",
                    reason="deeply negative edge after fill",
                    urgency=0.9,
                    exit_price=_suggest_exit_price(ctx, exit_cost, extra_buffer=0.001),
                )
            return PostFillAction(
                action="hold",
                reason="expected edge loss does not clear taker exit cost",
                urgency=0.1,
                exit_price=None,
            )

    if (
        ctx.post_fill_edge < params.tighten_edge_threshold
        and markout_bps <= params.tighten_markout_threshold_bps
    ):
        return PostFillAction(
            action="tighten_exit",
            reason="edge softened after fill; tighten the exit",
            urgency=0.5,
            exit_price=_suggest_exit_price(ctx, exit_cost * 0.25, extra_buffer=0.001),
        )

    return PostFillAction(
        action="hold",
        reason="post-fill edge remains acceptable",
        urgency=0.0,
        exit_price=None,
    )


def _latest_markout_bps(ctx: FillContext) -> float | None:
    for markout_bps in (
        ctx.post_fill_move_30s_bps,
        ctx.post_fill_move_15s_bps,
        ctx.post_fill_move_5s_bps,
    ):
        if markout_bps is not None:
            return markout_bps
    return None


def _taker_exit_cost(fill_price: float, params: PolicyParams) -> float:
    del params
    clamped_fill_price = _clamp_price(fill_price)
    return clamped_fill_price * dynamic_taker_fee_rate(fill_price)


def _scratch_is_worthwhile(edge: float, exit_cost: float, params: PolicyParams) -> bool:
    return abs(min(edge, 0.0)) > exit_cost + params.min_scratch_benefit


def _suggest_exit_price(ctx: FillContext, fee_buffer: float, *, extra_buffer: float) -> float | None:
    reference_price = _position_mid(ctx)
    if reference_price is None:
        reference_price = ctx.fill_price
    return round(_clamp_price(reference_price - fee_buffer - extra_buffer), 4)


def _position_mid(ctx: FillContext) -> float | None:
    if ctx.poly_mid_at_fill is None:
        return None

    yes_mid = ctx.poly_mid_at_fill
    markout_bps = _latest_markout_bps(ctx)
    if markout_bps is not None:
        move = markout_bps / 10000.0
        if ctx.direction == "BUY_YES":
            yes_mid += move
        else:
            yes_mid -= move

    if ctx.direction == "BUY_YES":
        return _clamp_price(yes_mid)
    return _clamp_price(1.0 - yes_mid)


def _clamp_price(price: float) -> float:
    return max(0.01, min(price, 0.99))
