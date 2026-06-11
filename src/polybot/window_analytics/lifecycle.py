from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from polybot.config import Settings
from polybot.domain import MarketSnapshot


class LifecycleState(str, Enum):
    WAITING = "WAITING"
    QUOTING = "QUOTING"
    SKEWING = "SKEWING"
    FLATTENING = "FLATTENING"
    PULLING = "PULLING"
    SETTLING = "SETTLING"
    COMPOUNDING = "COMPOUNDING"


@dataclass(slots=True)
class WindowBounds:
    window_start: datetime
    window_end: datetime


@dataclass(slots=True)
class LifecycleDecision:
    state: LifecycleState
    now: datetime
    window_start: datetime | None
    window_end: datetime | None
    seconds_since_start: float
    seconds_to_end: float
    seconds_to_next_transition: float
    flatten_aggression_ticks: int
    cross_spread: bool
    should_quote: bool
    should_skew: bool
    should_flatten: bool
    should_pull: bool
    should_settle: bool
    reason: str


def _to_utc_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)):
        timestamp = float(value)
        if timestamp > 1_000_000_000_000:
            timestamp /= 1000.0
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            return None
    return None


class FiveMinWindowLifecycle:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def resolve_window_bounds(self, snapshot: MarketSnapshot) -> WindowBounds | None:
        raw = snapshot.raw
        start = (
            _to_utc_datetime(raw.get("window_start"))
            or _to_utc_datetime(raw.get("btc_window_start"))
            or _to_utc_datetime(raw.get("window_start_ms"))
            or _to_utc_datetime(raw.get("btc_window_start_ms"))
        )
        end = (
            _to_utc_datetime(raw.get("window_end"))
            or _to_utc_datetime(raw.get("btc_window_end"))
            or _to_utc_datetime(raw.get("window_end_ms"))
            or _to_utc_datetime(raw.get("btc_window_end_ms"))
        )
        if start is None or end is None or end <= start:
            return None
        return WindowBounds(window_start=start, window_end=end)

    def evaluate(self, snapshot: MarketSnapshot, *, now: datetime | None = None) -> LifecycleDecision:
        current = _to_utc_datetime(now) or _to_utc_datetime(snapshot.raw.get("observed_at")) or datetime.now(timezone.utc)
        bounds = self.resolve_window_bounds(snapshot)
        if bounds is None:
            return LifecycleDecision(
                state=LifecycleState.WAITING,
                now=current,
                window_start=None,
                window_end=None,
                seconds_since_start=0.0,
                seconds_to_end=0.0,
                seconds_to_next_transition=0.0,
                flatten_aggression_ticks=0,
                cross_spread=False,
                should_quote=False,
                should_skew=False,
                should_flatten=False,
                should_pull=False,
                should_settle=False,
                reason="Window bounds unavailable",
            )

        start = bounds.window_start
        end = bounds.window_end
        seconds_since_start = (current - start).total_seconds()
        seconds_to_end = (end - current).total_seconds()

        quote_offset = float(self._settings.btc_5min_quote_start_offset_seconds)
        skew_start = float(self._settings.btc_5min_skew_start_seconds)
        flatten_before_end = float(self._settings.btc_5min_flatten_before_end_seconds)
        pull_before_end = float(self._settings.btc_5min_pull_before_end_seconds)
        settle_wait = float(self._settings.btc_5min_settle_wait_seconds)

        if current < start:
            state = LifecycleState.WAITING
            next_transition = (start - current).total_seconds()
            reason = "Window has not started"
        elif seconds_since_start < quote_offset:
            state = LifecycleState.WAITING
            next_transition = quote_offset - seconds_since_start
            reason = "Waiting for quote start offset"
        elif seconds_since_start < skew_start:
            state = LifecycleState.QUOTING
            next_transition = skew_start - seconds_since_start
            reason = "Establishing queue position with symmetric quotes"
        elif seconds_to_end > flatten_before_end:
            state = LifecycleState.SKEWING
            next_transition = seconds_to_end - flatten_before_end
            reason = "Directional skewing window is active"
        elif seconds_to_end > pull_before_end:
            state = LifecycleState.FLATTENING
            next_transition = seconds_to_end - pull_before_end
            reason = "Flattening inventory before pull deadline"
        elif seconds_to_end > 0:
            state = LifecycleState.PULLING
            next_transition = seconds_to_end
            reason = "Pulling resting orders and watching for in-flight fills"
        elif seconds_to_end > -settle_wait:
            state = LifecycleState.SETTLING
            next_transition = settle_wait + seconds_to_end
            reason = "Waiting for settlement confirmation"
        else:
            state = LifecycleState.COMPOUNDING
            next_transition = 0.0
            reason = "Window settled; bankroll can roll forward"

        flatten_aggression_ticks, cross_spread = self.flatten_aggression(seconds_to_end=seconds_to_end, state=state)
        return LifecycleDecision(
            state=state,
            now=current,
            window_start=start,
            window_end=end,
            seconds_since_start=max(seconds_since_start, 0.0),
            seconds_to_end=seconds_to_end,
            seconds_to_next_transition=max(next_transition, 0.0),
            flatten_aggression_ticks=flatten_aggression_ticks,
            cross_spread=cross_spread,
            should_quote=state in {LifecycleState.QUOTING, LifecycleState.SKEWING},
            should_skew=state == LifecycleState.SKEWING,
            should_flatten=state == LifecycleState.FLATTENING,
            should_pull=state == LifecycleState.PULLING,
            should_settle=state == LifecycleState.SETTLING,
            reason=reason,
        )

    def flatten_aggression(
        self,
        *,
        seconds_to_end: float,
        state: LifecycleState,
    ) -> tuple[int, bool]:
        max_slippage_ticks = max(int(self._settings.btc_5min_flatten_max_slippage_ticks), 0)
        if state == LifecycleState.PULLING:
            return max_slippage_ticks, max_slippage_ticks > 0
        if state != LifecycleState.FLATTENING:
            return 0, False
        pull_before_end = float(self._settings.btc_5min_pull_before_end_seconds)
        flatten_before_end = float(self._settings.btc_5min_flatten_before_end_seconds)
        flatten_window = max(flatten_before_end - pull_before_end, 0.0)
        # Preserve the current 10s/5s ladder for the default 20s flatten window,
        # but compress the stages when the configured window is shorter.
        final_stage_window = min(5.0, flatten_window / 2.0)
        middle_stage_window = min(5.0, max(flatten_window - final_stage_window, 0.0))
        stage_one_end = pull_before_end + final_stage_window + middle_stage_window
        stage_two_end = pull_before_end + final_stage_window
        if seconds_to_end > stage_one_end:
            return min(1, max_slippage_ticks), False
        if seconds_to_end > stage_two_end:
            return min(2, max_slippage_ticks), False
        return max_slippage_ticks, max_slippage_ticks > 0

    @staticmethod
    def needs_emergency_flatten(
        *,
        has_inventory: bool,
        cancel_rejected: bool,
        in_flight_fill_detected: bool,
    ) -> bool:
        return has_inventory and (cancel_rejected or in_flight_fill_detected)


__all__ = [
    "FiveMinWindowLifecycle",
    "LifecycleDecision",
    "LifecycleState",
    "WindowBounds",
]
