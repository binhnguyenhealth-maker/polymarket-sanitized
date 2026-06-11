from __future__ import annotations

from datetime import datetime, timedelta, timezone

from polybot.config import Settings
from polybot.domain import Lane, MarketSnapshot
from polybot.window_analytics.lifecycle import FiveMinWindowLifecycle, LifecycleState


def _snapshot(*, now: datetime, start: datetime, end: datetime) -> MarketSnapshot:
    return MarketSnapshot(
        market_id="btc5m-1",
        condition_id="btc5m-1",
        token_id="yes",
        question="BTC up or down?",
        slug="btc-updown-5m",
        outcome="Yes",
        lane=Lane.FAST,
        yes_price=0.51,
        no_price=0.49,
        best_bid=0.50,
        best_ask=0.52,
        spread=0.02,
        volume_24h=100000.0,
        liquidity=50000.0,
        hours_to_resolution=max((end - now).total_seconds() / 3600.0, 0.0),
        raw={
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "observed_at": now.isoformat(),
        },
    )


def test_state_transitions_follow_design_timing() -> None:
    settings = Settings(strategy_name="btc5m")
    lifecycle = FiveMinWindowLifecycle(settings)
    start = datetime(2026, 4, 8, 12, 0, tzinfo=timezone.utc)
    end = start + timedelta(minutes=5)

    assert lifecycle.evaluate(_snapshot(now=start - timedelta(seconds=1), start=start, end=end)).state == LifecycleState.WAITING
    assert lifecycle.evaluate(_snapshot(now=start + timedelta(seconds=10), start=start, end=end)).state == LifecycleState.QUOTING
    assert lifecycle.evaluate(_snapshot(now=start + timedelta(seconds=60), start=start, end=end)).state == LifecycleState.SKEWING
    assert lifecycle.evaluate(_snapshot(now=end - timedelta(seconds=30), start=start, end=end)).state == LifecycleState.FLATTENING
    assert lifecycle.evaluate(_snapshot(now=end - timedelta(seconds=10), start=start, end=end)).state == LifecycleState.PULLING
    assert lifecycle.evaluate(_snapshot(now=end + timedelta(seconds=5), start=start, end=end)).state == LifecycleState.SETTLING
    assert lifecycle.evaluate(_snapshot(now=end + timedelta(seconds=20), start=start, end=end)).state == LifecycleState.COMPOUNDING


def test_window_boundary_detection_accepts_epoch_millis() -> None:
    settings = Settings(strategy_name="btc5m")
    lifecycle = FiveMinWindowLifecycle(settings)
    start = datetime(2026, 4, 8, 12, 0, tzinfo=timezone.utc)
    end = start + timedelta(minutes=5)
    snapshot = MarketSnapshot(
        market_id="btc5m-1",
        condition_id="btc5m-1",
        token_id="yes",
        question="BTC up or down?",
        slug="btc-updown-5m",
        outcome="Yes",
        lane=Lane.FAST,
        yes_price=0.51,
        no_price=0.49,
        best_bid=0.50,
        best_ask=0.52,
        spread=0.02,
        volume_24h=100000.0,
        liquidity=50000.0,
        hours_to_resolution=0.0,
        raw={
            "btc_window_start_ms": int(start.timestamp() * 1000),
            "btc_window_end_ms": int(end.timestamp() * 1000),
        },
    )

    bounds = lifecycle.resolve_window_bounds(snapshot)

    assert bounds is not None
    assert bounds.window_start == start
    assert bounds.window_end == end


def test_flatten_aggression_escalates_over_time() -> None:
    settings = Settings(strategy_name="btc5m")
    lifecycle = FiveMinWindowLifecycle(settings)

    assert lifecycle.flatten_aggression(seconds_to_end=30.0, state=LifecycleState.FLATTENING) == (1, False)
    assert lifecycle.flatten_aggression(seconds_to_end=22.0, state=LifecycleState.FLATTENING) == (2, False)
    assert lifecycle.flatten_aggression(seconds_to_end=18.0, state=LifecycleState.FLATTENING)[1] is True


def test_flatten_aggression_respects_zero_slippage_cap() -> None:
    settings = Settings(strategy_name="btc5m", btc_5min_flatten_max_slippage_ticks=0)
    lifecycle = FiveMinWindowLifecycle(settings)

    assert lifecycle.flatten_aggression(seconds_to_end=18.0, state=LifecycleState.FLATTENING) == (0, False)
    assert lifecycle.flatten_aggression(seconds_to_end=10.0, state=LifecycleState.PULLING) == (0, False)


def test_flatten_aggression_compresses_for_short_flatten_windows() -> None:
    settings = Settings(
        strategy_name="btc5m",
        btc_5min_flatten_before_end_seconds=18,
        btc_5min_pull_before_end_seconds=15,
    )
    lifecycle = FiveMinWindowLifecycle(settings)

    assert lifecycle.flatten_aggression(seconds_to_end=17.5, state=LifecycleState.FLATTENING) == (2, False)
    assert lifecycle.flatten_aggression(seconds_to_end=16.25, state=LifecycleState.FLATTENING) == (2, True)


def test_pulling_race_detection_requires_inventory() -> None:
    assert FiveMinWindowLifecycle.needs_emergency_flatten(
        has_inventory=True,
        cancel_rejected=True,
        in_flight_fill_detected=False,
    )
    assert FiveMinWindowLifecycle.needs_emergency_flatten(
        has_inventory=True,
        cancel_rejected=False,
        in_flight_fill_detected=True,
    )
    assert not FiveMinWindowLifecycle.needs_emergency_flatten(
        has_inventory=False,
        cancel_rejected=True,
        in_flight_fill_detected=True,
    )
