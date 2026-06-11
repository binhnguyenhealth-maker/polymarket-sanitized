from __future__ import annotations


def inventory_ratio(inventory_notional: float, max_position_notional: float) -> float:
    if max_position_notional <= 0:
        return 0.0
    return max(-1.0, min(1.0, inventory_notional / max_position_notional))


def inventory_skew_bps(
    inventory_notional: float,
    *,
    max_position_notional: float,
    inventory_penalty_bps: float,
) -> float:
    return inventory_ratio(inventory_notional, max_position_notional) * inventory_penalty_bps
